#!/usr/bin/env python3
"""Run Vietnamese Legal RAG experiments on Kaggle GPUs.

    D=.agents/skills/kaggle-experiment/scripts/kaggle_rag.py
    .venv/bin/python $D data
    .venv/bin/python $D run --name exp009-full -- --retriever hybrid \\
        --llm Qwen/Qwen2.5-1.5B-Instruct --prompt instruct --repetition-penalty 1.15 \\
        --eval-csv data/res.csv --sample -1 --output exp009_hybrid_Qwen2.5-1.5B-Instruct_full.csv
    .venv/bin/python $D watch vn-legal-rag-exp009-full
    .venv/bin/python $D fetch vn-legal-rag-exp009-full

Private dataset ``<owner>/vn-legal-rag-data`` holds Dataset.zip, res.csv,
eval_subset_100.csv (and optionally faiss_db/). Code is shipped as
``<owner>/vn-legal-rag-code``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import click

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
JOB = HERE / "kernel_job.py"
STAGING = ROOT / "output" / "kaggle-staging"
DATA_SLUG = "vn-legal-rag-data"
CODE_SLUG = "vn-legal-rag-code"
KERNEL_PREFIX = "vn-legal-rag-"
GPU_SHAPE = "NvidiaTeslaT4"
LOG_KEYS = ("[kjob", "Starting RAG Runner", "Evaluating RAG", "Saved detailed", "Traceback", "Error", "FAILED", "TRAIN_EXIT")

SHIP_PATHS = (
    "src",
    "run_experiment.py",
    "pyproject.toml",
    "scripts",
)
# Keep Kaggle's preinstalled CUDA torch; pin/install the remaining RAG dependencies.
REQS = [
    "accelerate",
    "faiss-cpu",
    "langchain",
    "langchain-community",
    "langchain-core",
    "langchain-huggingface",
    "langchain-text-splitters",
    "numpy",
    "pandas",
    "python-dotenv",
    "rank-bm25",
    "rich",
    "scikit-learn",
    "sentence-transformers",
    "tqdm",
    "transformers",
]


def sh(cmd: list[str], check: bool = True) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    out = (proc.stdout + proc.stderr).strip()
    if check and proc.returncode:
        raise click.ClickException(f"{' '.join(cmd)} failed:\n{out}")
    return out


def git(*args: str, check: bool = True) -> str:
    return sh(["git", *args], check=check)


def git_version_info() -> tuple[str, str, str]:
    """Return (describe, short_commit, branch), tolerating an unborn HEAD."""
    commit = git("rev-parse", "--short", "HEAD", check=False).strip()
    if not commit or "fatal:" in commit:
        return f"unborn packed {datetime.now():%Y-%m-%d %H:%M}", "unborn", "main"
    describe = git("describe", "--always", "--dirty", check=False).strip() or commit
    branch = git("rev-parse", "--abbrev-ref", "HEAD", check=False).strip() or "HEAD"
    return f"{describe} packed {datetime.now():%Y-%m-%d %H:%M}", commit, branch


def owner() -> str:
    out = sh(["kaggle", "config", "view"], check=False)
    m = re.search(r"username:\s*(\S+)", out)
    return m.group(1) if m else "phucbb"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_versions(packages: list[str]) -> dict[str, str | None]:
    code = (
        "import importlib.metadata as m, json, sys\n"
        "out = {}\n"
        "for p in sys.argv[1:]:\n"
        "    try: out[p] = m.version(p)\n"
        "    except m.PackageNotFoundError: out[p] = None\n"
        "print(json.dumps(out))"
    )
    python = ROOT / ".venv" / "bin" / "python"
    result = subprocess.run(
        [str(python if python.exists() else sys.executable), "-c", code, *packages],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    return json.loads(result.stdout or "{}")


def requirements_text() -> str:
    versions = local_versions(REQS)
    lines = [f"{p}=={versions[p]}" if versions.get(p) else p for p in REQS]
    return "\n".join(lines) + "\n"


def pack_src() -> tuple[Path, str]:
    """Stage repository code into output/kaggle-staging/code/source/."""
    existing_paths = [p for p in SHIP_PATHS if (ROOT / p).exists()]
    listed = git("ls-files", "-co", "--exclude-standard", *existing_paths).splitlines()
    files: list[Path] = []
    seen: set[Path] = set()
    for name in listed:
        path = ROOT / name
        if path.is_file() and "__pycache__" not in path.parts and path not in seen:
            files.append(path)
            seen.add(path)

    status = git("status", "--porcelain")
    version, commit, branch = git_version_info()
    meta = {
        "commit": commit,
        "branch": branch,
        "clean": not status.strip(),
        "changed_files": [line[3:] for line in status.splitlines()],
        "shipped": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_version": version,
    }
    reqs = requirements_text()
    stage = STAGING / "code"
    if stage.exists():
        shutil.rmtree(stage)
    source_dir = stage / "source"
    source_dir.mkdir(parents=True)
    for path in sorted(files, key=lambda p: str(p.relative_to(ROOT))):
        dest = source_dir / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    for name, text in [
        ("SOURCE_VERSION", version + "\n"),
        (".kaggle/code_meta.json", json.dumps(meta, indent=2) + "\n"),
        (".kaggle/requirements.txt", reqs),
    ]:
        dest = source_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    size = sum(p.stat().st_size for p in source_dir.rglob("*") if p.is_file())
    manifest = {
        "source": version,
        "bytes": size,
        "n_files": len(files),
        "meta": meta,
    }
    (stage / "code_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (stage / "dataset-metadata.json").write_text(
        json.dumps({"title": CODE_SLUG, "id": f"{owner()}/{CODE_SLUG}", "licenses": [{"name": "CC0-1.0"}]}, indent=2)
    )
    click.echo(f"packed {len(files)} files ({size / 1e6:.2f} MB), {version}")
    return source_dir, version


def served_code_version() -> str:
    """The version vn-legal-rag-code serves now, if it is HEAD of a clean tree."""
    if git("status", "--porcelain").strip():
        raise click.ClickException("--reuse-code needs a clean tree")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["kaggle", "datasets", "download", f"{owner()}/{CODE_SLUG}", "-f", "code_manifest.json", "-p", tmp, "--force"],
            capture_output=True,
            cwd=ROOT,
        )
        manifest = json.loads((Path(tmp) / "code_manifest.json").read_text())
    head = git("rev-parse", "--short", "HEAD").strip()
    if manifest["meta"]["commit"] != head or not manifest["meta"]["clean"]:
        raise click.ClickException(f"{CODE_SLUG} serves {manifest['source']}, not a clean {head}; push without --reuse-code")
    click.echo(f"reusing {CODE_SLUG} {manifest['source']}")
    return manifest["source"]


def push_code_dataset(version: str) -> None:
    """Create or version the private vn-legal-rag-code dataset and wait until ready."""
    dataset = f"{owner()}/{CODE_SLUG}"
    stage = STAGING / "code"
    exists = subprocess.run(["kaggle", "datasets", "files", dataset], capture_output=True, cwd=ROOT).returncode == 0
    if exists:
        click.echo(sh(["kaggle", "datasets", "version", "-p", str(stage), "-r", "zip", "-m", f"code {version}"]))
    else:
        click.echo(sh(["kaggle", "datasets", "create", "-p", str(stage), "-r", "zip"]))
    status = ""
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(120):
            status = sh(["kaggle", "datasets", "status", dataset], check=False)
            if "ready" in status.lower():
                subprocess.run(
                    ["kaggle", "datasets", "download", dataset, "-f", "code_manifest.json", "-p", tmp, "--force"],
                    capture_output=True,
                    cwd=ROOT,
                )
                manifest = Path(tmp) / "code_manifest.json"
                if manifest.is_file() and json.loads(manifest.read_text()).get("source") == version:
                    click.echo(f"{dataset} ready with {version}")
                    return
            time.sleep(5)
    raise click.ClickException(f"{dataset} does not serve {version} after 10 min: {status}")


def write_kernel(slug: str, config: dict, *, internet: bool) -> Path:
    folder = STAGING / "kernels" / slug
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    header = f"import json\nCONFIG = json.loads({json.dumps(config)!r})\n\n"
    (folder / "kernel.py").write_text(header + JOB.read_text())
    size = (folder / "kernel.py").stat().st_size
    if size > 900_000:
        raise click.ClickException(f"kernel.py is {size / 1e6:.2f} MB; Kaggle caps script kernels at 1 MB")
    meta = {
        "id": f"{owner()}/{slug}",
        "title": slug,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": internet,
        "dataset_sources": [f"{owner()}/{DATA_SLUG}", f"{owner()}/{CODE_SLUG}"],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "machine_shape": GPU_SHAPE,
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return folder


def push(folder: Path) -> int | None:
    out = sh(["kaggle", "kernels", "push", "-p", str(folder)])
    click.echo(out)
    m = re.search(r"[Vv]ersion\s+(\d+)", out)
    return int(m.group(1)) if m else None


def kernel_status(kernel: str) -> str:
    out = sh(["kaggle", "kernels", "status", kernel], check=False)
    for state in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if state in out.upper():
            return state
    return out.splitlines()[-1] if out else "?"


def log_text(kernel: str) -> str:
    out = sh(["kaggle", "kernels", "logs", kernel], check=False)
    try:
        return "".join(str(e.get("data", "")) for e in json.loads(out))
    except (json.JSONDecodeError, AttributeError, TypeError):
        return out


def collect_outputs(raw: Path, run_name: str, dest: Path | None) -> tuple[int, Path]:
    """Copy results/*.csv to ROOT/results/ and logs to output/kaggle/<run_name>/."""
    log_dir = dest or (ROOT / "output" / "kaggle" / run_name)
    log_dir.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    n_csv = 0
    for csv_path in raw.rglob("*.csv"):
        if csv_path.is_file() and "results" in csv_path.parts:
            shutil.copy2(csv_path, results_dir / csv_path.name)
            click.echo(f"  result -> results/{csv_path.name}")
            n_csv += 1

    for name in ("train.exit", "stage.log", "cmd.txt", "SOURCE_VERSION", "kjob_failed.txt"):
        src = next(raw.rglob(name), None)
        if src and src.is_file():
            shutil.copy2(src, log_dir / name)

    return n_csv, log_dir


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def cli() -> None:
    """Kaggle Vietnamese Legal RAG experiment driver."""


@cli.command()
@click.option("--include-faiss", is_flag=True, help="Also package local faiss_db/ (~517 MB) to skip indexing on Kaggle.")
def data(include_faiss: bool) -> None:
    """Create or version the private dataset: Dataset.zip + res.csv + eval_subset_100.csv."""
    dataset = f"{owner()}/{DATA_SLUG}"
    stage = STAGING / "data"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    zip_src = ROOT / "data" / "Dataset.zip"
    if not zip_src.is_file():
        raise click.ClickException(f"missing {zip_src}")
    shutil.copy2(zip_src, stage / "Dataset.zip.raw")

    for csv_name in ("res.csv", "eval_subset_100.csv", "eval_in_corpus_51.csv"):
        csv_src = ROOT / "data" / csv_name
        if not csv_src.is_file():
            raise click.ClickException(f"missing {csv_src}")
        shutil.copy2(csv_src, stage / csv_name)

    if include_faiss:
        faiss_src = ROOT / "faiss_db"
        if not (faiss_src / "index.faiss").is_file():
            raise click.ClickException(f"missing {faiss_src / 'index.faiss'}")
        shutil.copytree(faiss_src, stage / "faiss_db")

    files = sorted(p for p in stage.rglob("*") if p.is_file())
    source_tag = git_version_info()[0]
    manifest = {
        "source": source_tag,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "files": {
            str(p.relative_to(stage)): {"sha256": file_sha256(p), "bytes": p.stat().st_size} for p in files
        },
    }
    (stage / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (stage / "dataset-metadata.json").write_text(
        json.dumps({"title": DATA_SLUG, "id": dataset, "licenses": [{"name": "CC0-1.0"}]}, indent=2)
    )
    total = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
    click.echo(f"staged {len(manifest['files'])} files ({total / 1e6:.1f} MB)")

    exists = subprocess.run(["kaggle", "datasets", "files", dataset], capture_output=True, cwd=ROOT).returncode == 0
    if exists:
        click.echo(
            sh(
                [
                    "kaggle",
                    "datasets",
                    "version",
                    "-p",
                    str(stage),
                    "-r",
                    "zip",
                    "-m",
                    f"{DATA_SLUG} {manifest['source']}",
                ]
            )
        )
    else:
        click.echo(sh(["kaggle", "datasets", "create", "-p", str(stage), "-r", "zip"]))
    status = ""
    for _ in range(120):
        status = sh(["kaggle", "datasets", "status", dataset], check=False)
        if "ready" in status.lower():
            click.echo(f"{dataset} ready")
            return
        time.sleep(10)
    raise click.ClickException(f"{dataset} not ready after 20 min: {status}")


@cli.command("run", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
@click.option("--name", required=True, help="Run name; kernel vn-legal-rag-<name>.")
@click.option("--max-hours", type=float, default=11.5, show_default=True)
@click.option(
    "--gpus",
    default="all",
    show_default=True,
    help='CUDA devices for the kernel: "all" (both T4s), or a CUDA_VISIBLE_DEVICES value like "0" or "0,1".',
)
@click.option("--save-index", is_flag=True, help="Copy built FAISS index into /kaggle/working/faiss_db/ on exit.")
@click.option("--no-internet", is_flag=True)
@click.option("--dry-run", is_flag=True, help="Write the kernel folder, do not push.")
@click.option(
    "--reuse-code",
    is_flag=True,
    help="Attach the vn-legal-rag-code version already pushed instead of a new one. Needs a clean tree.",
)
@click.pass_context
def run_kernel(
    ctx: click.Context,
    name: str,
    max_hours: float,
    gpus: str,
    save_index: bool,
    no_internet: bool,
    dry_run: bool,
    reuse_code: bool,
) -> None:
    """Push a GPU kernel that runs run_experiment.py (args after -- go to run_experiment.py)."""
    run_args = list(ctx.args)
    if run_args[:1] == ["--"]:
        run_args = run_args[1:]
    if not run_args:
        raise click.ClickException("give run_experiment.py flags after --, e.g. -- --retriever hybrid --sample 25")
    run_name = slugify(name)
    slug = f"{KERNEL_PREFIX}{run_name}"[:50]
    config = {
        "mode": "run",
        "name": run_name,
        "max_hours": max_hours,
        "gpus": gpus,
        "save_index": save_index,
        "run_args": run_args,
    }
    version = served_code_version() if reuse_code else pack_src()[1]
    config["source_version"] = version
    folder = write_kernel(slug, config, internet=not no_internet)
    click.echo(f"{folder}: run_experiment.py {' '.join(run_args)} ({version})")
    if dry_run:
        return
    dataset = f"{owner()}/{DATA_SLUG}"
    status = sh(["kaggle", "datasets", "status", dataset], check=False)
    if "ready" not in status.lower():
        raise click.ClickException(f"{dataset} is not ready ({status!r}); run `data` first")
    if not reuse_code:
        push_code_dataset(version)
    push(folder)
    click.echo(f"follow: .venv/bin/python {HERE.relative_to(ROOT)}/kaggle_rag.py watch {slug}")


@cli.command()
@click.argument("kernel")
def status(kernel: str) -> None:
    """One-shot status of a Kaggle kernel."""
    kernel = kernel if "/" in kernel else f"{owner()}/{kernel}"
    state = kernel_status(kernel)
    click.echo(f"{kernel} {state}")
    click.echo(sh(["kaggle", "kernels", "status", kernel], check=False))


@cli.command()
@click.argument("kernel")
@click.option("--dest", type=click.Path(path_type=Path), default=None, help="Log directory (default: output/kaggle/<name>/).")
def fetch(kernel: str, dest: Path | None) -> None:
    """Download kernel output: CSVs -> results/, logs -> output/kaggle/<name>/."""
    kernel = kernel if "/" in kernel else f"{owner()}/{kernel}"
    run_name = slugify(kernel.split("/")[-1].removeprefix(KERNEL_PREFIX))
    raw = ROOT / "output" / "kaggle" / "_raw" / run_name
    if raw.exists():
        shutil.rmtree(raw)
    sh(["kaggle", "kernels", "output", kernel, "-p", str(raw), "-o"], check=False)
    n_csv, log_dir = collect_outputs(raw, run_name, dest)
    failed = next(raw.rglob("kjob_failed.txt"), None)
    exit_file = next(raw.rglob("train.exit"), None)
    click.echo(f"fetched {n_csv} result CSV(s) -> results/, logs -> {log_dir}")
    if failed:
        click.echo(f"kjob_failed: {failed.read_text().strip()}")
    code = exit_file.read_text().strip() if exit_file else "?"
    click.echo(f"train.exit={code}")
    raise SystemExit(0 if code == "0" else 1)


@cli.command()
@click.argument("kernel")
@click.option("--poll-minutes", type=float, default=5, show_default=True)
@click.option("--dest", type=click.Path(path_type=Path), default=None)
def watch(kernel: str, poll_minutes: float, dest: Path | None) -> None:
    """Poll a kernel, print key log lines, then fetch results and logs."""
    kernel = kernel if "/" in kernel else f"{owner()}/{kernel}"
    seen = 0
    started = time.monotonic()
    while True:
        state = kernel_status(kernel)
        lines = [line for line in log_text(kernel).splitlines() if any(key in line for key in LOG_KEYS)]
        for line in lines[seen:]:
            click.echo(f"  {line[:220]}")
        seen = max(seen, len(lines))
        click.echo(f"{datetime.now():%H:%M} {kernel} {state} ({(time.monotonic() - started) / 60:.0f} min)")
        if state in ("COMPLETE", "ERROR", "CANCEL"):
            break
        time.sleep(poll_minutes * 60)

    run_name = slugify(kernel.split("/")[-1].removeprefix(KERNEL_PREFIX))
    raw = ROOT / "output" / "kaggle" / "_raw" / run_name
    for _ in range(3):
        if raw.exists():
            shutil.rmtree(raw)
        sh(["kaggle", "kernels", "output", kernel, "-p", str(raw), "-o"], check=False)
        if next(raw.rglob("train.exit"), None) or next(raw.rglob("kjob_failed.txt"), None):
            break
        time.sleep(30)

    n_csv, log_dir = collect_outputs(raw, run_name, dest)
    failed = next(raw.rglob("kjob_failed.txt"), None)
    exit_file = next(raw.rglob("train.exit"), None)
    click.echo(f"fetched {n_csv} result CSV(s) -> results/, logs -> {log_dir}")
    if failed:
        click.echo(f"kjob_failed: {failed.read_text().strip()}")
    code = exit_file.read_text().strip() if exit_file else "?"
    click.echo(f"train.exit={code}")
    raise SystemExit(0 if code == "0" else 1)


@cli.command()
def quota() -> None:
    """Print Kaggle GPU quota (needs kaggle CLI >= 2.2)."""
    out = sh(["kaggle", "quota"], check=False)
    if not out or "No such command" in out or "invalid choice" in out.lower():
        click.echo("kaggle quota unavailable; upgrade: uv add --dev 'kaggle>=2.2' then use .venv/bin/kaggle")
        click.echo(out)
        raise SystemExit(1)
    click.echo(out)


if __name__ == "__main__":
    venv_bin = ROOT / ".venv" / "bin"
    if venv_bin.is_dir():
        os.environ["PATH"] = f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    cli()
