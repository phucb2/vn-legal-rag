<!-- What: design tokens and shared UI components for scripts/ browsers. When: styling a new interactive-ui page. -->

# Design system for interactive UIs

Copy these tokens and components into each tool's HTML. Use the Be Vietnam Pro
font stack for crisp Vietnamese legal diacritics. Light scheme only.

## Tokens

Put this block in every page. Never hard-code colours outside these variables.

```css
:root {
  color-scheme: light;
  --ink: #1c1c1c;
  --muted: #5c6168;
  --line: #d9d9d6;
  --bg: #f4f3ef;
  --card: #fff;
  --accent: #1d4e89;
  --bad: #a3271a;
  --good: #d9ecdc;
  --warn-bg: #f9dcd6;
  --highlight-bg: #f8e8bf;
  --neutral-bg: #e6e6e2;
}
```

| Token | Use |
| --- | --- |
| `--ink` | Body text, active toggle fill |
| `--muted` | Labels, secondary text |
| `--line` | Borders, separators |
| `--bg` | Page background |
| `--card` | Header, aside, cards |
| `--accent` | Focus ring, marks, histogram bars |
| `--bad` | Errors, destructive hints |
| `--good` | Pass / matched / high-score badge |
| `--warn-bg` | Error/mismatch/low-score highlight |
| `--highlight-bg` | Warning / citation / partial match highlight |
| `--neutral-bg` | Neutral tag / secondary badge |

## Typography

```html
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=Noto+Sans+Mono:wght@400;600&subset=vietnamese&display=swap">
```

- Body: `font: 15px/1.6 "Be Vietnam Pro", "Segoe UI", Roboto, "Noto Sans", Arial, sans-serif`
- Code / IDs / `kbd`: `"Noto Sans Mono", Consolas, monospace`
- `h1`: 18px, weight 600
- Labels (`.label`): 12–13px, `color: var(--muted)`
- `button, input, select { font: inherit; color: inherit; }`

## Base layout

```css
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  display: flex;
  flex-direction: column;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.6 "Be Vietnam Pro", "Segoe UI", Roboto, "Noto Sans", Arial, sans-serif;
}
button { cursor: pointer; }
button:disabled { opacity: 0.45; cursor: default; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
```

**Header + optional split pane** (list/detail review style):

```css
header {
  display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
  padding: 12px 16px; border-bottom: 1px solid var(--line); background: var(--card);
}
header h1 { font-size: 18px; margin: 0; font-weight: 600; }
.layout { flex: 1; min-height: 0; display: grid; grid-template-columns: 340px 1fr; }
aside { border-right: 1px solid var(--line); background: var(--card); display: flex; flex-direction: column; min-height: 0; }
main { overflow: auto; padding: 16px 24px 64px; min-width: 0; }
```

**Single-column page**: wrap content in `.page` with padding.

**Breakpoints:** at `max-width: 680px`, collapse `.layout` to one column and hide
secondary table columns.

## Shared components

### Toolbar / button group

```css
.group { display: flex; flex-wrap: wrap; gap: 6px; }
.group button, .pager button, .plain {
  border: 1px solid var(--line); background: var(--card); padding: 4px 10px;
}
button.on { background: var(--ink); color: #fff; border-color: var(--ink); }
.small {
  border: 1px solid var(--line); background: transparent;
  padding: 0 8px; font-size: 13px; white-space: nowrap;
}
.small:hover { border-color: var(--ink); }
.add {
  border: 1px solid var(--ink); background: var(--ink); color: #fff; padding: 7px 16px;
}
```

Use `.group` with `role="group"` and an `aria-label`. Mark the active filter with
`button.on`.

### Search filter

```css
#q {
  flex: 1; min-width: 180px;
  border: 1px solid var(--line); background: var(--bg); padding: 7px 10px;
}
```

```html
<input id="q" type="search" placeholder="Filter" aria-label="Filter">
```

Filter client-side with `fold()` (below).

### Sortable table with expandable rows

- Header cells: `th button` or `th[aria-sort]` for the active column.
- Expand with `tr.open > td` spanning the detail (ground truth, prediction, retrieved passages).
- Detail cell uses `background: var(--bg)` and nested `.qa-card` cards.

### Side list + pager

- `#list` scrolls inside `aside`.
- Selected row: `button.item.on` with `background: #e3ecf5` and
  `box-shadow: inset 3px 0 0 var(--accent)`.
- Pager buttons reuse `.group` / `.pager` styles.

### Facet picker + mini histogram

```css
.label { font-size: 12px; color: var(--muted); }
.facet { display: grid; grid-template-columns: 48px 1fr; gap: 6px; align-items: baseline; }
.hist {
  display: flex; align-items: flex-end; gap: 2px; height: 40px;
  border-bottom: 1px solid var(--line);
}
.hist button {
  flex: 1; height: 100%; border: 0; padding: 0; background: transparent;
  display: flex; align-items: flex-end; justify-content: center;
}
.hist i {
  display: block; width: 100%; max-width: 24px; min-height: 1px;
  background: var(--accent); border-radius: 4px 4px 0 0;
}
.hist.picked button:not(.on) i { opacity: 0.3; }
.hist button.on { background: transparent; }
.hist button:hover i { background: var(--ink); opacity: 1; }
```

Each bar is a `<button>` containing `<i style="height: N%">` so clicks filter.

### QA & retrieved passage card

```css
.qa-card { background: var(--card); border: 1px solid var(--line); padding: 10px 12px; margin-bottom: 10px; }
.qa-head {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  justify-content: space-between; font-size: 13px; color: var(--muted); margin-bottom: 6px;
}
.passage {
  background: var(--bg); border-left: 3px solid var(--accent);
  padding: 6px 10px; margin: 6px 0; font-size: 14px; white-space: pre-wrap;
}
.badge {
  display: inline-block; font-size: 12px; padding: 1px 6px;
  border: 1px solid var(--line); background: var(--neutral-bg);
}
.badge.good { background: var(--good); }
.badge.warn { background: var(--highlight-bg); }
.badge.bad { background: var(--warn-bg); color: var(--bad); }
```

### Status / alert / empty

```html
<p id="message" role="alert"></p>
<span id="copied" role="status"></span>
<p class="empty">No rows match.</p>
```

```css
.empty { color: var(--muted); padding: 12px; margin: 0; }
```

### Version badge + history drawer (required for editable stores)

```html
<details class="history">
  <summary>
    <span class="version" id="version">v—</span>
    · history
  </summary>
  <ol id="history-list"></ol>
  <button type="button" class="plain" id="restore">Restore selected as new version</button>
</details>
```

```css
.version {
  display: inline-block; font: 600 12px/1.6 "Be Vietnam Pro", sans-serif;
  padding: 0 6px; background: var(--good); border: 1px solid var(--line);
}
.history { margin: 8px 0; border: 1px solid var(--line); background: var(--card); padding: 8px 12px; }
.history ol { margin: 8px 0; padding-left: 1.2em; font-size: 13px; color: var(--muted); }
```

Show `version`, `updated_at`, and a short `source` label in the header subtitle.
On source mismatch, show a warning banner using `--bad` text on `--warn-bg` background.

### Debug panel (required)

```html
<details class="debug" id="debug">
  <summary>Debug · <span id="debug-summary">—</span></summary>
  <div class="debug-rules" id="debug-rules"></div>
  <div class="debug-stats" id="debug-stats"></div>
  <label class="label">Compare to
    <select id="debug-version" aria-label="Compare to version"></select>
  </label>
</details>
```

```css
.debug { margin: 8px 0; border: 1px solid var(--line); background: var(--card); padding: 8px 12px; }
.debug .sev-error { color: var(--bad); font-weight: 600; }
.debug .sev-warn { color: var(--ink); }
.debug .sev-info { color: var(--muted); }
```

Fill from `/api/check` (same payload as `--check`). Link each finding that has
`sample_id` to `?id=...` (or `#row-...`).

## JavaScript helpers

Repeat in every page (no shared JS file yet):

```js
const $ = (id) => document.getElementById(id);
const esc = (text) => String(text).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fold = (text) => text.normalize("NFC").toLowerCase();

async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const data = await res.json();
  if (data.error) $("message").textContent = data.error;
  else $("message").textContent = "";
  if (res.status === 409) {
    // Stale base_version: apply server state, do not retry the same edit.
    return { stale: true, ...data };
  }
  if (!res.ok && !data.error) $("message").textContent = `HTTP ${res.status}`;
  return data;
}
```

Edits must include `base_version` from the last successful payload:

```js
await api("POST", "/api/annotations", { index, label, note, base_version: state.version });
```

## Accessibility

- `:focus-visible` outline on interactive elements.
- `aria-label` on search, add, and filter controls.
- `role="alert"` for errors, `role="status"` for transient confirms.
- Prefer `<button>` over clickable `<div>`.

## Sharing rule

Each tool keeps its own `.html` file. Copy the token block and needed component
CSS **unchanged**. If the same block appears in three or more tools, propose
extracting `scripts/ui_common.css` in a follow-up (not part of creating this
skill).
