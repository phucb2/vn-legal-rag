<!-- What: versioned store contract for interactive-ui edits. When: saving or migrating edited data. -->

# Versioned store (no loss, no mix-up)

Every editable output from an interactive UI goes through this store. The goal:
never lose an edit, never silently mix two sources, never overwrite a past
version in place.

```text
UI edit (base_version) → Lock → version match?
  no  → HTTP 409 + current state (client reloads)
  yes → append edits.jsonl → snapshot vN.json → atomic replace current file
```

## File layout

For a current store at `data/<name>.json`:

```text
data/<name>.json                 # current (tracked in git when under data/)
data/<name>_history/
  edits.jsonl                    # append-only; never rewrite or delete
  v0001.json                     # full snapshot at version 1
  v0002.json
  ...
  v0000_legacy.json              # only after migrating a pre-version file
```

One store per tool and output. Do not share a history folder across tools.

`results/` CSVs from `run_experiment.py` and `runs/` outputs are **never**
overwritten by a UI. If a UI only annotates (e.g. error tags, failure modes,
or curated subset flags), keep the store under `data/`; if it exports derived
artifacts, write to a new folder under `runs/` (`<name>_vN` or a timestamp) and
still version any human choices under `data/`.

## Current file schema

```json
{
  "version": 3,
  "parent": 2,
  "updated_at": "2026-11-25T04:20:00+00:00",
  "tool": "browse_eval",
  "source": {
    "eval_csv": "data/eval_subset_100.csv",
    "eval_csv_sha256": "…",
    "results_csv": "results/exp006_final_hybrid_Qwen2.5-1.5B-Instruct_n100.csv",
    "results_csv_sha256": "…"
  },
  "data": { }
}
```

| Field | Meaning |
| --- | --- |
| `version` | Monotonic integer, starts at 1 |
| `parent` | Previous version, or `null` for v1 |
| `updated_at` | UTC ISO-8601 |
| `tool` | Script name that owns the store |
| `source` | Fingerprints of inputs that the UI depended on |
| `data` | Tool-specific payload (e.g. `annotations`, `flagged_ids`) |

The client always sends `base_version` equal to the last `version` it rendered.

## Edit log row

One JSON object per line in `edits.jsonl`:

```json
{
  "version": 3,
  "parent": 2,
  "at": "2026-11-25T04:20:00+00:00",
  "action": "tag",
  "payload": { "index": 12, "tag": "missing_citation" },
  "before_hash": "…",
  "after_hash": "…"
}
```

`before_hash` / `after_hash` are sha256 of the canonical JSON of the current-file
body (sorted keys, no trailing whitespace ambiguity — use the same dumps helper
everywhere). `action` is a short verb (`add`, `remove`, `tag`, `restore`, …).

## Write order

Under the process `Lock`:

1. Load current `version` and hash.
2. If client `base_version != current.version`, return **HTTP 409** with the full
   current payload (and `error: "stale version; reload"`). Do not write.
3. Validate the edit (schema, normalize, business rules). On failure return 400
   with `error` and the unchanged state.
4. Build the next document: `version = current + 1`, `parent = current`, new
   `updated_at`, same `tool` / `source` unless intentionally refreshed, new `data`.
5. Append one line to `edits.jsonl`, flush, and `fsync` the file.
6. Write `data/<name>_history/vNNNN.json` via `.tmp` then `Path.replace`.
7. Write `data/<name>.json` via `.tmp` then `Path.replace`.

Never delete or rewrite history. Never rewrite an old `vNNNN.json`.

## Undo / restore

Restore does **not** move a pointer backwards. It:

1. Loads the chosen snapshot.
2. Creates a **new** version whose `data` copies that snapshot and whose `parent`
   is the current version.
3. Logs `action: "restore"` with `payload: { "from": N }`.

## Startup integrity

Before serving:

1. If the current file is missing, start empty at version 0 conceptually and let
   the first edit create v1 (or create v1 with empty `data` on first launch —
   pick one and document it in the tool).
2. Replay `edits.jsonl` from empty (or from `v0000_legacy` if present) and compute
   the expected hash of the latest state.
3. Compare to the hash of the current file. On mismatch: **refuse to start**,
   print both hashes and the last log version, exit non-zero.
4. Check `source` fingerprints against the files on disk. On mismatch: start, but
   set a warning flag in the API payload so the UI shows the banner.

## Legacy migration

If `data/<name>.json` exists but has no `version` field:

1. Copy the raw file to `data/<name>_history/v0000_legacy.json`.
2. Write current as version 1 with `parent: null`, `data` = previous contents,
   `tool` set, `source` filled, `updated_at` now.
3. Append a log row `action: "migrate"` with empty payload and matching hashes.
4. Do this once, automatically on first open of the new store code.

## No mix-up rules

- One store path per tool output. Name it after the tool (`eval_annotations`, etc.).
- `source` must list every input file that affects counts, rows, or metrics.
  Changing `results/<exp>.csv` or `data/eval_subset_100.csv` without updating
  `source` must surface the banner.
- When recording an experiment or qualitative analysis in `ExperimentNote.md`,
  name the store file and its `version` (e.g. `eval_annotations.json v4`).
- `results/*.csv` files already use unique experiment names; do not overwrite them
  from a UI.

## Git

Track `data/<name>.json` and `data/<name>_history/` in git. Do not track `runs/`.
Commit store changes when the user asks; do not invent experiment scores.
