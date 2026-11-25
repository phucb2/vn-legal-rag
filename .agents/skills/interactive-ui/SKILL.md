<!-- What: how to build a local enter/edit/debug UI under scripts/. When: before creating or changing such a tool. -->
---
name: interactive-ui
description: >-
  Build or change a local interactive browser under scripts/ to enter, edit,
  review, or debug Vietnamese Legal RAG data, evaluation results, and annotations.
  Use when the user asks for a UI, editor, table, browser, review tool, or debug
  panel that saves choices or annotations. Covers design tokens, shared
  components, versioned saves, and rule/stats checks.
---

# Interactive UI for Vietnamese Legal RAG

Read this skill before writing or changing a local tool under `scripts/` that
lets a person enter, edit, review, or debug RAG data, retrieved passages, or
evaluation results (`results/*.csv`, `data/eval_subset_100.csv`, `data/res.csv`).

Companion docs in this folder:

| File | Read when |
| --- | --- |
| [DESIGN.md](DESIGN.md) | Styling the page or adding a shared component |
| [VERSIONING.md](VERSIONING.md) | Saving edited data without loss or mix-up |
| [DEBUG.md](DEBUG.md) | Adding a rule/stats debug panel or `--check` |

This skill writes instructions only. Do not invent a shared `scripts/ui_common.*`
unless the same CSS block already appears in three or more tools and the user
agrees.

## Workflow

1. **Confirm the store.** What data is edited, the path under `data/` (for
   human annotations or curated subsets) or `runs/` (for derived outputs; keep
   `results/` for `run_experiment.py` CSVs), and which inputs fingerprint as
   `source` (e.g. `data/eval_subset_100.csv`, `results/<exp>.csv`). Ask if unclear.
2. **Copy the server skeleton** below. Bind to `127.0.0.1`, pick the next free
   `877x` port (start at **8770**).
3. **Apply [DESIGN.md](DESIGN.md).** Copy the `:root` tokens and the components
   you need. No external JS frameworks.
4. **Add versioned storage** per [VERSIONING.md](VERSIONING.md). Every write goes
   through the store. Never overwrite a previous version in place.
5. **Add the debug panel and `--check`** per [DEBUG.md](DEBUG.md). Panel and CLI
   call the same Python functions.
6. **Document the tool** in `README.md` (Repository Structure section).
7. **Run and verify** with the checklist at the end.

## Server skeleton

- `ThreadingHTTPServer(("127.0.0.1", port), handler)`.
- Subclass `BaseHTTPRequestHandler` with strict path safety (`Path.resolve()` +
  `is_relative_to(...)` check) when serving static assets.
- One HTML file next to the script, e.g. `scripts/browse_eval.html`.
- `argparse` with `--port`, the data/results paths, `--check`, and `--format`
  (`text` / `json`) for the check mode.
- Edits: `POST` / `DELETE` with `Content-Type: application/json` only. Cap body
  with `MAX_BODY` (4096 is fine for short edits; raise only if needed). Refuse
  cross-origin preflight needs by staying same-origin.
- Serialise writes with a `threading.Lock`.
- Every JSON response returns the **full state** plus `error` (empty string when
  fine). Include `version` so the client can send `base_version` on the next
  edit.
- On stale `base_version`, return **HTTP 409** with the current state (see
  VERSIONING.md).

Do not:

- Edit or write under `data/export_1/`, `data/Dataset.zip`, `data/res.csv`, or
  `data/eval_subset_100.csv`.
- Load React, Vue, or other external JS frameworks.
- Write files outside the versioned store path for that tool.
- Bind to `0.0.0.0` (localhost only).

## How to run

Use `uv run` with `PYTHONPATH=src`. If the tool imports `torch` alongside
`faiss-cpu` on macOS, set `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1`
(matching `run_experiment.py`) to avoid OpenMP runtime collisions:

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 PYTHONPATH=src uv run python scripts/browse_eval.py
PYTHONPATH=src uv run python scripts/browse_eval.py --check
```

Open `http://127.0.0.1:<port>` after the server prints its line.

## Verification checklist

Before calling the tool done:

- [ ] Server starts and serves the HTML page.
- [ ] An edit persists after stop and restart.
- [ ] A second client (or a forced stale `base_version`) gets HTTP 409 and the UI
      reloads state without applying the old edit.
- [ ] Replaying `edits.jsonl` from empty matches the current file hash (startup
      check passes).
- [ ] `--check` text/JSON matches the debug panel for the same rules and stats.
- [ ] `--check` exits non-zero when any rule has severity `error`.
- [ ] `README.md` lists the new script and HTML.
