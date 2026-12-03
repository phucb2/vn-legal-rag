#!/usr/bin/env python3
"""Interactive browser for Vietnamese Legal RAG Q&A pairs, references, and results.

Follows .agents/skills/interactive-ui/ (versioned store, HTTP 409 conflict
handling, debug rules/stats, and --check CLI).

Checks registered in RULES / STATS:
- Rules: unknown_sample_id, invalid_annotation, stale_source, empty_prediction,
  prompt_leakage
- Stats: corpus_coverage, annotation_counts, cosine_hist, version_delta

Run:
    PYTHONPATH=src uv run python scripts/browse_qa.py
    PYTHONPATH=src uv run python scripts/browse_qa.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import unicodedata
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_CSV = ROOT / "data" / "eval_subset_100.csv"
DEFAULT_DOCS_DIR = ROOT / "data" / "export_1"
DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_STORE_PATH = ROOT / "data" / "qa_annotations.json"
HTML_PATH = Path(__file__).resolve().parent / "browse_qa.html"
MAX_BODY = 16384
MAX_NOTE_LEN = 1000

VALID_TAGS = (
    "correct",
    "missing_citation",
    "hallucination",
    "retrieval_miss",
    "incomplete",
    "prompt_leak",
    "repetition_loop",
)

PROMPT_LEAK_MARKERS = ("<|im_start|>", "<|im_end|>", "Ngữ cảnh:", "Ngữ cảnh pháp lý:")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def normalize_vbpl_to_filename(vbpl: str) -> str:
    """Convert VBPL code like '14/2022/TT-NHNN' to '14_2022_TT-NHNN.txt'."""
    cleaned = unicodedata.normalize("NFC", re.sub(r"\s+", "", vbpl.strip()))
    if not cleaned or cleaned.lower() == "nan" or "khôngtríchxuất" in cleaned.lower():
        return ""
    if cleaned.endswith(".txt"):
        return cleaned.replace("/", "_")
    return cleaned.replace("/", "_") + ".txt"


class VersionedAnnotationStore:
    """Append-only versioned JSON store under data/qa_annotations.json."""

    def __init__(self, path: Path, tool: str, source: dict[str, Any]) -> None:
        self.path = path
        self.history_dir = path.with_name(f"{path.stem}_history")
        self.edits_path = self.history_dir / "edits.jsonl"
        self.tool = tool
        self.expected_source = source
        self.lock = threading.Lock()
        self.state = self._load_and_verify()

    def _empty_doc(self) -> dict[str, Any]:
        return {
            "version": 0,
            "parent": None,
            "updated_at": None,
            "tool": self.tool,
            "source": self.expected_source,
            "data": {"annotations": {}},
        }

    def _snapshot_path(self, version: int) -> Path:
        return self.history_dir / f"v{version:04d}.json"

    def _apply_edit(self, data: dict[str, Any], action: str, payload: dict[str, Any]) -> dict[str, Any]:
        annotations = {str(k): dict(v) for k, v in data.get("annotations", {}).items()}
        if action == "annotate":
            idx = str(payload["index"])
            entry = {
                "tags": list(payload.get("tags", [])),
                "note": str(payload.get("note", "")),
                "flagged": bool(payload.get("flagged", False)),
                "updated_at": payload.get("at", ""),
            }
            if not entry["tags"] and not entry["note"] and not entry["flagged"]:
                annotations.pop(idx, None)
            else:
                annotations[idx] = entry
        elif action == "restore":
            snap = json.loads(self._snapshot_path(int(payload["from"])).read_text(encoding="utf-8"))
            return snap["data"]
        elif action == "migrate":
            return data
        else:
            raise ValueError(f"Unknown edit action: {action!r}")
        return {"annotations": annotations}

    def _load_and_verify(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._empty_doc()

        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if "version" not in raw:
            # Legacy migration
            self.history_dir.mkdir(parents=True, exist_ok=True)
            legacy_path = self.history_dir / "v0000_legacy.json"
            atomic_write_text(legacy_path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
            doc = {
                "version": 1,
                "parent": None,
                "updated_at": utc_now(),
                "tool": self.tool,
                "source": self.expected_source,
                "data": raw if isinstance(raw, dict) and "annotations" in raw else {"annotations": {}},
            }
            after_hash = sha256_bytes(canonical_dumps(doc).encode("utf-8"))
            row = {
                "version": 1,
                "parent": None,
                "at": doc["updated_at"],
                "action": "migrate",
                "payload": {},
                "before_hash": after_hash,
                "after_hash": after_hash,
            }
            with self.edits_path.open("a", encoding="utf-8") as f:
                f.write(canonical_dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
            atomic_write_text(self._snapshot_path(1), json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
            atomic_write_text(self.path, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
            return doc

        # Replay edits.jsonl to verify integrity
        if not self.edits_path.is_file():
            raise RuntimeError(f"Missing edit log {self.edits_path} for existing store {self.path}")

        legacy_path = self.history_dir / "v0000_legacy.json"
        if legacy_path.is_file():
            legacy_raw = json.loads(legacy_path.read_text(encoding="utf-8"))
            replayed_data = legacy_raw if isinstance(legacy_raw, dict) and "annotations" in legacy_raw else {"annotations": {}}
        else:
            replayed_data = {"annotations": {}}

        last_doc: dict[str, Any] | None = None
        for line_no, line in enumerate(self.edits_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            action = row["action"]
            payload = dict(row.get("payload", {}))
            if action == "annotate":
                payload["at"] = row["at"]
            replayed_data = self._apply_edit(replayed_data, action, payload)
            snap_path = self._snapshot_path(int(row["version"]))
            if not snap_path.is_file():
                raise RuntimeError(f"Missing snapshot {snap_path} referenced at edits.jsonl line {line_no}")
            snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
            if canonical_dumps(snap_doc["data"]) != canonical_dumps(replayed_data):
                raise RuntimeError(
                    f"Integrity mismatch at v{row['version']}: snapshot data differs from replayed edits.jsonl"
                )
            last_doc = snap_doc

        if last_doc is None:
            raise RuntimeError(f"No edits found in {self.edits_path} for {self.path}")

        disk_hash = sha256_bytes(canonical_dumps(raw).encode("utf-8"))
        replay_hash = sha256_bytes(canonical_dumps(last_doc).encode("utf-8"))
        if disk_hash != replay_hash:
            raise RuntimeError(
                f"Store integrity mismatch for {self.path}: file={disk_hash[:12]} != replay={replay_hash[:12]} (v{last_doc['version']})"
            )
        return raw

    def history_entries(self) -> list[dict[str, Any]]:
        if not self.edits_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.edits_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            entries.append(
                {
                    "version": row["version"],
                    "parent": row["parent"],
                    "at": row["at"],
                    "action": row["action"],
                    "payload": row.get("payload", {}),
                }
            )
        return entries

    def load_snapshot(self, version: int) -> dict[str, Any] | None:
        p = self._snapshot_path(version)
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def source_mismatch(self) -> list[str]:
        if self.state.get("version", 0) == 0:
            return []
        saved = self.state.get("source", {})
        mismatches = []
        for key, expected_val in self.expected_source.items():
            if saved.get(key) != expected_val:
                mismatches.append(key)
        return mismatches

    def commit(self, base_version: int, action: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
        with self.lock:
            cur = self.state
            cur_ver = int(cur.get("version", 0))
            if base_version != cur_ver:
                return HTTPStatus.CONFLICT, cur, f"stale version (got {base_version}, current {cur_ver}); reloaded"

            now = utc_now()
            edit_payload = dict(payload)
            if action == "annotate":
                edit_payload["at"] = now
            try:
                new_data = self._apply_edit(cur["data"], action, edit_payload)
            except Exception as exc:
                return HTTPStatus.BAD_REQUEST, cur, str(exc)

            new_ver = cur_ver + 1
            next_doc = {
                "version": new_ver,
                "parent": cur_ver if cur_ver > 0 else None,
                "updated_at": now,
                "tool": self.tool,
                "source": self.expected_source,
                "data": new_data,
            }
            before_hash = sha256_bytes(canonical_dumps(cur).encode("utf-8"))
            after_hash = sha256_bytes(canonical_dumps(next_doc).encode("utf-8"))
            row = {
                "version": new_ver,
                "parent": next_doc["parent"],
                "at": now,
                "action": action,
                "payload": payload,
                "before_hash": before_hash,
                "after_hash": after_hash,
            }
            self.history_dir.mkdir(parents=True, exist_ok=True)
            with self.edits_path.open("a", encoding="utf-8") as f:
                f.write(canonical_dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
            atomic_write_text(self._snapshot_path(new_ver), json.dumps(next_doc, ensure_ascii=False, indent=2) + "\n")
            atomic_write_text(self.path, json.dumps(next_doc, ensure_ascii=False, indent=2) + "\n")
            self.state = next_doc
            return HTTPStatus.OK, next_doc, ""


# ---------------------------------------------------------------------------
# Rule-based & Stats-based Debug Checks (shared by --check and /api/check)
# ---------------------------------------------------------------------------

def rule_unknown_sample_id(state: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    valid_ids: set[str] = context["valid_ids"]
    findings: list[dict[str, Any]] = []
    for idx_str in sorted(state.get("data", {}).get("annotations", {})):
        if idx_str not in valid_ids:
            findings.append(
                {
                    "id": f"unknown_id:{idx_str}",
                    "rule": "unknown_sample_id",
                    "severity": "error",
                    "message": f"Annotation references missing row index {idx_str}",
                    "sample_id": int(idx_str) if idx_str.isdigit() else None,
                }
            )
    return findings


def rule_invalid_annotation(state: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    annotations = state.get("data", {}).get("annotations", {})
    if not isinstance(annotations, dict):
        return [
            {
                "id": "schema:annotations",
                "rule": "invalid_annotation",
                "severity": "error",
                "message": "data.annotations must be a JSON object",
                "sample_id": None,
            }
        ]
    for idx_str, entry in sorted(annotations.items()):
        sid = int(idx_str) if idx_str.isdigit() else None
        tags = entry.get("tags", [])
        note = entry.get("note", "")
        if not isinstance(tags, list) or any(t not in VALID_TAGS for t in tags):
            findings.append(
                {
                    "id": f"bad_tag:{idx_str}",
                    "rule": "invalid_annotation",
                    "severity": "error",
                    "message": f"Row {idx_str} has unknown tag(s): {tags}",
                    "sample_id": sid,
                }
            )
        if len(set(tags)) != len(tags):
            findings.append(
                {
                    "id": f"dup_tag:{idx_str}",
                    "rule": "invalid_annotation",
                    "severity": "error",
                    "message": f"Row {idx_str} has duplicate tags",
                    "sample_id": sid,
                }
            )
        if not isinstance(note, str) or len(note) > MAX_NOTE_LEN:
            findings.append(
                {
                    "id": f"bad_note:{idx_str}",
                    "rule": "invalid_annotation",
                    "severity": "error",
                    "message": f"Row {idx_str} note exceeds {MAX_NOTE_LEN} chars or is invalid",
                    "sample_id": sid,
                }
            )
    return findings


def rule_stale_source(state: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    mismatches: list[str] = context.get("source_mismatches", [])
    return [
        {
            "id": f"stale_source:{key}",
            "rule": "stale_source",
            "severity": "warn",
            "message": f"Input fingerprint changed since last save: {key}",
            "sample_id": None,
        }
        for key in mismatches
    ]


def rule_empty_prediction(state: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for row in context.get("rows", []):
        if row.get("has_prediction") and not (row.get("prediction") or "").strip():
            findings.append(
                {
                    "id": f"empty_pred:{row['index']}",
                    "rule": "empty_prediction",
                    "severity": "warn",
                    "message": f"Row {row['index']} has an empty prediction",
                    "sample_id": row["index"],
                }
            )
    return findings


def rule_prompt_leakage(state: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for row in context.get("rows", []):
        pred = row.get("prediction") or ""
        hit = next((m for m in PROMPT_LEAK_MARKERS if m in pred), None)
        if hit:
            findings.append(
                {
                    "id": f"prompt_leak:{row['index']}",
                    "rule": "prompt_leakage",
                    "severity": "warn",
                    "message": f"Row {row['index']} prediction contains prompt marker {hit!r}",
                    "sample_id": row["index"],
                }
            )
    return findings


def stat_corpus_coverage(state: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    rows = context.get("rows", [])
    total = len(rows)
    with_vbpl = sum(1 for r in rows if r["vbpl"])
    in_corpus = sum(1 for r in rows if r["vbpl_in_corpus"])
    retrieved_hit = sum(
        1 for r in rows if r["vbpl_file"] and r["vbpl_file"] in r.get("retrieved_files", [])
    )
    return {
        "id": "corpus_coverage",
        "title": "Reference & Corpus Coverage",
        "kind": "table",
        "columns": ["metric", "count", "total", "rate"],
        "rows": [
            {
                "metric": "Has VBPL code",
                "count": with_vbpl,
                "total": total,
                "rate": round(with_vbpl / total, 4) if total else 0.0,
            },
            {
                "metric": "VBPL file in data/export_1",
                "count": in_corpus,
                "total": total,
                "rate": round(in_corpus / total, 4) if total else 0.0,
            },
            {
                "metric": "VBPL hit in retrieved_sources",
                "count": retrieved_hit,
                "total": total,
                "rate": round(retrieved_hit / total, 4) if total else 0.0,
            },
        ],
    }


def stat_annotation_counts(state: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    annotations = state.get("data", {}).get("annotations", {})
    rows_by_id = {str(r["index"]): r for r in context.get("rows", [])}
    tag_rows: list[dict[str, Any]] = []
    for tag in VALID_TAGS:
        matched = [rows_by_id[k] for k, v in annotations.items() if tag in v.get("tags", []) and k in rows_by_id]
        cos_vals = [r["metrics"]["Cosine_Similarity"] for r in matched if r.get("metrics") and "Cosine_Similarity" in r["metrics"]]
        rl_vals = [r["metrics"]["ROUGE_L"] for r in matched if r.get("metrics") and "ROUGE_L" in r["metrics"]]
        tag_rows.append(
            {
                "tag": tag,
                "count": len(matched),
                "mean_cosine": round(sum(cos_vals) / len(cos_vals), 4) if cos_vals else None,
                "mean_rouge_l": round(sum(rl_vals) / len(rl_vals), 4) if rl_vals else None,
            }
        )
    return {
        "id": "annotation_counts",
        "title": "Annotations by Tag",
        "kind": "table",
        "columns": ["tag", "count", "mean_cosine", "mean_rouge_l"],
        "rows": tag_rows,
    }


def stat_cosine_hist(state: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    bins = [0] * 10
    for r in context.get("rows", []):
        cos = (r.get("metrics") or {}).get("Cosine_Similarity")
        if cos is None:
            continue
        b = min(9, max(0, int(float(cos) * 10)))
        bins[b] += 1
    return {
        "id": "cosine_hist",
        "title": "Cosine Similarity Distribution",
        "kind": "hist",
        "rows": [{"bin": f"{i/10:.1f}-{(i+1)/10:.1f}", "count": bins[i]} for i in range(10)],
    }


def stat_version_delta(state: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    other = context.get("other")
    if not other:
        return {
            "id": "version_delta",
            "title": "Delta vs Selected Version",
            "kind": "table",
            "columns": ["metric", "current", "other", "delta"],
            "rows": [],
        }
    cur_ann = state.get("data", {}).get("annotations", {})
    oth_ann = other.get("data", {}).get("annotations", {})
    cur_flagged = sum(1 for v in cur_ann.values() if v.get("flagged"))
    oth_flagged = sum(1 for v in oth_ann.values() if v.get("flagged"))
    return {
        "id": "version_delta",
        "title": f"Delta vs v{other.get('version')}",
        "kind": "table",
        "columns": ["metric", "current", "other", "delta"],
        "rows": [
            {"metric": "Annotated rows", "current": len(cur_ann), "other": len(oth_ann), "delta": len(cur_ann) - len(oth_ann)},
            {"metric": "Flagged rows", "current": cur_flagged, "other": oth_flagged, "delta": cur_flagged - oth_flagged},
        ],
    }


RULES = [
    rule_unknown_sample_id,
    rule_invalid_annotation,
    rule_stale_source,
    rule_empty_prediction,
    rule_prompt_leakage,
]
STATS = [stat_corpus_coverage, stat_annotation_counts, stat_cosine_hist, stat_version_delta]


def run_checks(state: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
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


# ---------------------------------------------------------------------------
# Dataset & Results Loader
# ---------------------------------------------------------------------------

class QABrowserContext:
    def __init__(self, eval_csv: Path, docs_dir: Path, results_dir: Path, results_csv: Path | None) -> None:
        self.eval_csv = eval_csv
        self.docs_dir = docs_dir
        self.results_dir = results_dir
        self.corpus_files: dict[str, str] = (
            {unicodedata.normalize("NFC", p.name): p.name for p in docs_dir.iterdir() if p.is_file()}
            if docs_dir.is_dir()
            else {}
        )
        self.results_csv = results_csv if (results_csv and results_csv.is_file()) else self._default_results_csv()
        self.rows = self._load_rows(self.results_csv)

    def _default_results_csv(self) -> Path | None:
        if not self.results_dir.is_dir():
            return None
        preferred = self.results_dir / "exp006_final_hybrid_Qwen2.5-1.5B-Instruct_n100.csv"
        if preferred.is_file():
            return preferred
        csvs = sorted(self.results_dir.glob("*.csv"))
        return csvs[0] if csvs else None

    def available_results(self) -> list[str]:
        if not self.results_dir.is_dir():
            return []
        return sorted(p.name for p in self.results_dir.glob("*.csv"))

    def source_fingerprints(self) -> dict[str, str]:
        fp = {
            "eval_csv": str(self.eval_csv.relative_to(ROOT)) if self.eval_csv.is_relative_to(ROOT) else str(self.eval_csv),
            "eval_csv_sha256": sha256_file(self.eval_csv),
        }
        if self.results_csv and self.results_csv.is_file():
            fp["results_csv"] = (
                str(self.results_csv.relative_to(ROOT))
                if self.results_csv.is_relative_to(ROOT)
                else str(self.results_csv)
            )
            fp["results_csv_sha256"] = sha256_file(self.results_csv)
        return fp

    def _load_rows(self, results_csv: Path | None) -> list[dict[str, Any]]:
        df = pd.read_csv(self.eval_csv)
        df = df.dropna(subset=["Câu Hỏi", "Trả lời"]).reset_index(drop=True)

        res_by_idx: dict[int, dict[str, Any]] = {}
        if results_csv and results_csv.is_file():
            rdf = pd.read_csv(results_csv)
            for i, r in rdf.iterrows():
                idx = int(r["index"]) if "index" in rdf.columns and pd.notna(r["index"]) else int(i)
                sources_raw = str(r["retrieved_sources"]) if "retrieved_sources" in rdf.columns and pd.notna(r["retrieved_sources"]) else ""
                retrieved_files = [s.strip() for s in sources_raw.split(";") if s.strip()]
                metrics = {}
                for col in ("Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L", "Containment"):
                    if col in rdf.columns and pd.notna(r[col]):
                        metrics[col] = round(float(r[col]), 4)
                res_by_idx[idx] = {
                    "prediction": "" if pd.isna(r.get("prediction")) else str(r.get("prediction", "")),
                    "retrieved_files": retrieved_files,
                    "metrics": metrics,
                }

        rows: list[dict[str, Any]] = []
        for idx, row in df.iterrows():
            vbpl = "" if pd.isna(row.get("Số hiệu VBPL (Trích xuất)")) else str(row.get("Số hiệu VBPL (Trích xuất)", "")).strip()
            vbpl_file = normalize_vbpl_to_filename(vbpl)
            urax = "" if pd.isna(row.get("Câu trả lời của URAx-Law")) else str(row.get("Câu trả lời của URAx-Law", "")).strip()
            res = res_by_idx.get(int(idx))
            retrieved_files = res["retrieved_files"] if res else []
            rows.append(
                {
                    "index": int(idx),
                    "question": str(row["Câu Hỏi"]).strip(),
                    "ground_truth": str(row["Trả lời"]).strip(),
                    "vbpl": "" if "không trích xuất" in vbpl.lower() else vbpl,
                    "vbpl_file": self.corpus_files.get(vbpl_file, vbpl_file),
                    "vbpl_in_corpus": bool(vbpl_file and vbpl_file in self.corpus_files),
                    "urax_answer": urax,
                    "has_prediction": res is not None,
                    "prediction": res["prediction"] if res else "",
                    "retrieved_files": [
                        {"name": self.corpus_files.get(unicodedata.normalize("NFC", fn), fn), "in_corpus": unicodedata.normalize("NFC", fn) in self.corpus_files}
                        for fn in retrieved_files
                    ],
                    "metrics": res["metrics"] if res else {},
                }
            )
        return rows

    def switch_results(self, filename: str) -> None:
        if not filename:
            self.results_csv = None
            self.rows = self._load_rows(None)
            return
        candidate = (self.results_dir / filename).resolve()
        if not candidate.is_relative_to(self.results_dir.resolve()) or not candidate.is_file():
            raise FileNotFoundError(f"Results CSV not found: {filename}")
        self.results_csv = candidate
        self.rows = self._load_rows(candidate)

    def read_doc(self, filename: str) -> str:
        candidate = (self.docs_dir / filename).resolve()
        if not candidate.is_relative_to(self.docs_dir.resolve()) or not candidate.is_file():
            raise FileNotFoundError(f"Document not found: {filename}")
        return candidate.read_text(encoding="utf-8", errors="replace")


def make_handler(ctx: QABrowserContext, store: VersionedAnnotationStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _state_payload(self, error: str = "") -> dict[str, Any]:
            st = store.state
            return {
                "version": st.get("version", 0),
                "updated_at": st.get("updated_at"),
                "tool": st.get("tool"),
                "source": st.get("source"),
                "source_mismatch": store.source_mismatch(),
                "annotations": st.get("data", {}).get("annotations", {}),
                "history": store.history_entries(),
                "valid_tags": list(VALID_TAGS),
                "eval_csv": ctx.eval_csv.name,
                "results_csv": ctx.results_csv.name if ctx.results_csv else "",
                "available_results": ctx.available_results(),
                "rows": ctx.rows,
                "error": error,
            }

        def _read_json_body(self) -> dict[str, Any]:
            ctype = self.headers.get("Content-Type", "")
            if not ctype.startswith("application/json"):
                raise ValueError("Content-Type must be application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                raise ValueError(f"Request body must be 1..{MAX_BODY} bytes")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(HTML_PATH.read_text(encoding="utf-8"))
                return
            if parsed.path == "/api/state":
                self._send_json(HTTPStatus.OK, self._state_payload())
                return
            if parsed.path == "/api/doc":
                qs = parse_qs(parsed.query)
                name = (qs.get("name") or [""])[0]
                try:
                    text = ctx.read_doc(name)
                    self._send_json(HTTPStatus.OK, {"name": name, "text": text, "error": ""})
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"name": name, "text": "", "error": str(exc)})
                return
            if parsed.path == "/api/check":
                qs = parse_qs(parsed.query)
                cmp_raw = (qs.get("compare_version") or [""])[0]
                other = store.load_snapshot(int(cmp_raw)) if cmp_raw.isdigit() else None
                check_ctx = {
                    "valid_ids": {str(r["index"]) for r in ctx.rows},
                    "rows": ctx.rows,
                    "source_mismatches": store.source_mismatch(),
                    "other": other,
                }
                self._send_json(HTTPStatus.OK, run_checks(store.state, check_ctx))
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {parsed.path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, self._state_payload(error=str(exc)))
                return

            if parsed.path == "/api/results":
                try:
                    ctx.switch_results(str(body.get("filename", "")))
                    store.expected_source = ctx.source_fingerprints()
                    self._send_json(HTTPStatus.OK, self._state_payload())
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, self._state_payload(error=str(exc)))
                return

            base_version = body.get("base_version")
            if not isinstance(base_version, int):
                self._send_json(HTTPStatus.BAD_REQUEST, self._state_payload(error="base_version integer is required"))
                return

            if parsed.path == "/api/annotations":
                idx = body.get("index")
                valid_ids = {r["index"] for r in ctx.rows}
                if not isinstance(idx, int) or idx not in valid_ids:
                    self._send_json(HTTPStatus.BAD_REQUEST, self._state_payload(error=f"Unknown row index: {idx!r}"))
                    return
                tags = body.get("tags", [])
                note = body.get("note", "")
                flagged = bool(body.get("flagged", False))
                if not isinstance(tags, list) or any(t not in VALID_TAGS for t in tags):
                    self._send_json(HTTPStatus.BAD_REQUEST, self._state_payload(error="Invalid tags"))
                    return
                if not isinstance(note, str) or len(note) > MAX_NOTE_LEN:
                    self._send_json(HTTPStatus.BAD_REQUEST, self._state_payload(error=f"Note must be <= {MAX_NOTE_LEN} chars"))
                    return
                tags = list(dict.fromkeys(tags))
                status, _, err = store.commit(
                    base_version,
                    "annotate",
                    {"index": idx, "tags": tags, "note": note.strip(), "flagged": flagged},
                )
                self._send_json(status, self._state_payload(error=err))
                return

            if parsed.path == "/api/restore":
                ver = body.get("version")
                if not isinstance(ver, int) or store.load_snapshot(ver) is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, self._state_payload(error=f"Unknown version: {ver!r}"))
                    return
                status, _, err = store.commit(base_version, "restore", {"from": ver})
                self._send_json(status, self._state_payload(error=err))
                return

            self._send_json(HTTPStatus.NOT_FOUND, self._state_payload(error=f"Unknown path: {parsed.path}"))

    return Handler


def format_check_text(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [f"errors={s['errors']} warns={s['warns']} infos={s['infos']}"]
    for f in report["findings"]:
        lines.append(f"{f['severity'].upper():<6} {f['rule']:<20} {f['id']:<18} {f['message']}")
    for st in report["stats"]:
        lines.append("")
        lines.append(st["id"])
        if st["kind"] == "hist":
            for r in st["rows"]:
                lines.append(f"  {r['bin']:<10} {r['count']}")
        elif st["rows"]:
            cols = st["columns"]
            lines.append("  " + "  ".join(f"{c:<16}" for c in cols))
            for r in st["rows"]:
                lines.append("  " + "  ".join(f"{str(r.get(c, '')):<16}" for c in cols))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Browse Vietnamese Legal RAG Q&A pairs, references, and results")
    parser.add_argument("--port", type=int, default=8770, help="Localhost port (default: 8770)")
    parser.add_argument("--eval-csv", type=Path, default=DEFAULT_EVAL_CSV, help="Path to eval Q&A CSV")
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR, help="Path to legal corpus directory")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Path to results CSV directory")
    parser.add_argument("--results-csv", type=Path, default=None, help="Initial results CSV to overlay")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE_PATH, help="Versioned annotation store JSON path")
    parser.add_argument("--check", action="store_true", help="Run rule and stats checks and exit")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="Output format for --check")
    args = parser.parse_args()

    if not args.eval_csv.is_file():
        print(f"Missing eval CSV: {args.eval_csv}", file=sys.stderr)
        raise SystemExit(2)

    ctx = QABrowserContext(args.eval_csv, args.docs_dir, args.results_dir, args.results_csv)
    try:
        store = VersionedAnnotationStore(args.store, tool="browse_qa", source=ctx.source_fingerprints())
    except Exception as exc:
        print(f"Store integrity error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.check:
        check_ctx = {
            "valid_ids": {str(r["index"]) for r in ctx.rows},
            "rows": ctx.rows,
            "source_mismatches": store.source_mismatch(),
            "other": None,
        }
        report = run_checks(store.state, check_ctx)
        if args.format == "json":
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_check_text(report))
        raise SystemExit(1 if report["summary"]["errors"] > 0 else 0)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ctx, store))
    print(f"Serving Q&A browser at http://127.0.0.1:{args.port} ({len(ctx.rows)} rows)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)


if __name__ == "__main__":
    main()
