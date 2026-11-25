<!-- What: rule-based and stats-based debug contract for interactive UIs. When: adding a debug panel or --check. -->

# Debug: rules and stats

Every interactive UI that edits or reviews data must expose the same checks in
two places:

1. A collapsible **debug panel** in the HTML (see DESIGN.md).
2. A CLI **`--check`** mode that does not start the server.

Both call the same Python functions so results cannot diverge.

## Rule-based checks

A rule is a function:

```python
def rule_name(state: dict, context: dict) -> list[dict]:
    """Return zero or more findings."""
```

Each finding:

```python
{
    "id": "dup:12",              # stable id for this finding
    "rule": "no_duplicate",      # rule name
    "severity": "error",         # error | warn | info
    "message": "Row 12 appears twice in annotations",
    "sample_id": 12,             # or None when global (e.g. res.csv / eval_subset_100.csv index)
}
```

Collect rules in one list:

```python
RULES = [rule_no_duplicate, rule_empty_prediction, rule_stale_source, ...]
```

Put shared rules next to the domain code under `src/assignment/` when more than
one script needs them; otherwise keep them in the script.

### Suggested rules (pick what fits)

| Rule | Severity | Idea |
| --- | --- | --- |
| Duplicate key after `normalize` | error | Same index or normalized key twice in a list |
| Empty / whitespace-only / overlong entry | error | Reject bad input already at write; still check file |
| Conflicting membership / tags | error | Row tagged in mutually exclusive categories |
| Unknown sample id referenced | error | Annotation points at missing `index` in `eval_csv` |
| Schema / type mismatch | error | Wrong types in `data` |
| Stale `source` fingerprint | warn | `eval_csv` or `results_csv` changed since last save |
| Empty prediction or repetition loop | warn | `prediction == ""` or repeated n-gram loop in results |
| Prompt leakage in prediction | warn | `<|im_start|>`, `Ngữ cảnh:`, etc. leaked into output |

`severity=error` fails `--check` (exit code 1). `warn` and `info` print but exit 0
unless you also pass a stricter flag (optional; default is errors only).

## Stats-based checks

A stat is a function:

```python
def stat_name(state: dict, context: dict) -> dict:
    """Return a named distribution or table."""
```

Return shape:

```python
{
    "id": "metrics_by_tag",
    "title": "Metrics by annotation tag",
    "kind": "table",            # table | hist | compare
    "columns": ["tag", "count", "cosine", "jaccard", "rouge_l"],
    "rows": [
        {"tag": "missing_citation", "count": 14, "cosine": 0.612, "jaccard": 0.184, "rouge_l": 0.195},
    ],
    "slices": {"prompt": "instruct"},   # optional active filters
}
```

For histograms use `kind: "hist"` and `rows` of `{ "bin": "…", "count": N }`.

### Suggested stats

| Stat | Notes |
| --- | --- |
| Metric summary (`Cosine_Similarity`, `Jaccard_Similarity`, `Token_Overlap`, `BLEU_Score`, `ROUGE_L`) | Always show `count` next to mean scores |
| Score distribution histogram | Bucket `Cosine_Similarity` or `ROUGE_L` into bins |
| Counts per failure tag / retrieval hit | e.g. empty prediction, prompt leakage, VBPL citation hit |
| Outliers | Flag rows beyond IQR or \|z\| > 2 |
| Delta vs baseline / version N | Same stat on current vs baseline CSV or snapshot |

Never show a rate or mean without the underlying sample count.

## Shared runner

```python
def run_checks(state: dict, context: dict) -> dict:
    findings = [f for rule in RULES for f in rule(state, context)]
    stats = [stat(state, context) for stat in STATS]
    errors = sum(1 for f in findings if f["severity"] == "error")
    return {
        "findings": findings,
        "stats": stats,
        "summary": {
            "errors": errors,
            "warns": sum(1 for f in findings if f["severity"] == "warn"),
            "infos": sum(1 for f in findings if f["severity"] == "info"),
        },
    }
```

- `GET /api/check` → `run_checks(...)` JSON (also include optional
  `compare_version` query to load a snapshot into `context["other"]`).
- Debug panel fetches `/api/check` and renders findings + stats.
- `--check` prints the same object.

## CLI

```text
--check              run checks and exit (no server)
--format text|json   default text
```

Text output example:

```text
errors=1 warns=2 infos=0
ERROR  unknown_id    row:999  Annotation points at missing index 999
WARN   stale_source  source   results_csv sha mismatch
...
metrics_by_tag
  tag               count  cosine  jaccard  rouge_l
  missing_citation  14     0.6120  0.1840   0.1950
```

Exit codes:

- `0` — no `error` findings
- `1` — at least one `error`, or integrity failure before checks
- `2` — usage / missing files

## Debug panel behaviour

1. Summary line: `errors=N warns=N infos=N` (feeds `#debug-summary`).
2. Findings grouped by severity (`error`, then `warn`, then `info`). Each row
   shows `rule`, `message`, and a link when `sample_id` is set (`?id=…`).
3. Stats: tables as HTML tables; `hist` using the `.hist` component from
   DESIGN.md.
4. Version select: choosing `vN` re-fetches `/api/check?compare_version=N` and
   shows delta stats when provided.

## Rules for agents defining new checks

When the user asks to "debug" a rule-based or stats-based approach:

1. Write the rule/stat functions first (pure, testable).
2. Register them in `RULES` / `STATS`.
3. Wire `--check` and `/api/check` to `run_checks` only — no duplicate logic in JS.
4. Add one or two pytest cases under `tests/` for the new rules if they live in
   `src/assignment/`.
5. Document the check names in the tool's module docstring.
