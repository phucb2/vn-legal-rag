"""Runs inside a Kaggle script kernel. kaggle_rag.py prepends:

    CONFIG  dict: {"mode": "run", "name": ..., "run_args": [...], ...}

Code comes from the attached private dataset ``vn-legal-rag-code`` (source/),
because Kaggle caps script kernel source at 1 MB. Data comes from
``vn-legal-rag-data``.

Installs packages, links data/ and results/, then runs run_experiment.py.
Always exits 0 so /kaggle/working is saved; train.exit holds the real exit code.

``kaggle_rag.py`` prepends ``import json`` and ``CONFIG = ...`` above this file,
so there must be no ``from __future__`` here (it has to be the first statement).
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
SRC = Path("/tmp/rag_assignment")
T0 = time.time()
ENTRYPOINT = "run_experiment.py"
DEFAULT_REQS = [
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


def log(msg: str) -> None:
    print(f"[kjob {time.time() - T0:7.0f}s] {msg}", flush=True)


def sh(cmd: str, check: bool = True) -> int:
    log(f"$ {cmd}")
    return subprocess.run(cmd, shell=True, check=check).returncode


def find_dirs(marker: str, max_depth: int = 6) -> list[Path]:
    hits = []
    for root, dirs, files in os.walk(INPUT):
        depth = len(Path(root).relative_to(INPUT).parts)
        if marker in files:
            hits.append(Path(root))
        if depth >= max_depth:
            dirs.clear()
    return sorted(hits)


def unpack_source() -> str:
    found = find_dirs("code_manifest.json")
    if not found:
        raise RuntimeError("vn-legal-rag-code not attached (no code_manifest.json under /kaggle/input)")
    code_root = found[0]
    tar_path = code_root / "source.tar.gz"
    extracted = code_root / "source"
    if SRC.exists():
        shutil.rmtree(SRC)
    SRC.mkdir(parents=True, exist_ok=True)
    if extracted.is_dir():
        for item in extracted.iterdir():
            dest = SRC / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)
        log(f"copied extracted source/ from {code_root.name}")
    elif tar_path.is_file():
        with tarfile.open(tar_path) as tar:
            tar.extractall(SRC, filter="data")
        log(f"extracted {tar_path.name}")
    else:
        raise RuntimeError(f"vn-legal-rag-code has neither source/ nor source.tar.gz under {code_root}")

    os.environ["PYTHONPATH"] = f"{SRC / 'src'}:{os.environ.get('PYTHONPATH', '')}"
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    gpus = CONFIG.get("gpus", "all")  # noqa: F821
    if gpus and gpus != "all":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus)
    else:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    os.chdir(SRC)
    version = (SRC / "SOURCE_VERSION").read_text().strip() if (SRC / "SOURCE_VERSION").is_file() else "?"
    log(f"source {version} from {code_root.name}")
    expected = CONFIG.get("source_version")  # noqa: F821
    if expected and version != expected:
        raise RuntimeError(f"vn-legal-rag-code serves {version!r}, but this kernel was pushed with {expected!r}")
    return version


def disk_report() -> None:
    for path in ("/kaggle/working", "/tmp"):
        total, used, free = shutil.disk_usage(path)
        log(f"disk {path}: {free / 1e9:.0f} GB free of {total / 1e9:.0f} GB")


def install_packages() -> None:
    """Install RAG deps from .kaggle/requirements.txt, preserving Kaggle's CUDA torch."""
    req = SRC / ".kaggle" / "requirements.txt"
    if req.is_file():
        sh(f"{sys.executable} -m pip install -q -r {shlex.quote(str(req))}")
    else:
        sh(f"{sys.executable} -m pip install -q " + " ".join(DEFAULT_REQS))


def _link_replace(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    dst.symlink_to(src)


def link_data() -> Path:
    """Link export_1/, res.csv, eval_subset_100.csv, and optional faiss_db/ from vn-legal-rag-data."""
    found = find_dirs("data_manifest.json")
    if not found:
        raise RuntimeError("vn-legal-rag-data not attached (no data_manifest.json under /kaggle/input)")
    data_root = found[0]
    manifest = json.loads((data_root / "data_manifest.json").read_text())
    log(f"data dataset {data_root.name}: {manifest.get('source', '?')}, {len(manifest.get('files', {}))} files")

    data_dir = SRC / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Corpus: Kaggle auto-extracts Dataset.zip into export_1/; keep zip/raw fallback.
    export_src = next((p for p in data_root.rglob("export_1") if p.is_dir()), None)
    zip_path = data_root / "Dataset.zip.raw"
    if not zip_path.is_file():
        zip_path = data_root / "Dataset.zip"
    export_dst = data_dir / "export_1"
    if export_src is not None:
        _link_replace(export_src, export_dst)
        log(f"linked corpus {export_src} -> {export_dst}")
    elif zip_path.is_file():
        log(f"unzip {zip_path.name} -> {data_dir}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(data_dir)
        if not export_dst.is_dir():
            raise RuntimeError(f"unzip left no export_1/ under {data_dir}")
    else:
        raise RuntimeError(f"no export_1/ or Dataset.zip under {data_root}")

    for csv_name in ("res.csv", "eval_subset_100.csv", "eval_in_corpus_51.csv"):
        csv_src = data_root / csv_name
        if csv_src.is_file():
            _link_replace(csv_src, data_dir / csv_name)
        elif csv_name in ("res.csv", "eval_subset_100.csv"):
            raise RuntimeError(f"missing {csv_name} under {data_root}")

    faiss_src = data_root / "faiss_db"
    if faiss_src.is_dir() and (faiss_src / "index.faiss").is_file():
        _link_replace(faiss_src, SRC / "faiss_db")
        log(f"linked prebuilt faiss_db -> {SRC / 'faiss_db'}")

    log("linked data CSVs (res.csv, eval_subset_100.csv)")
    return data_root


def _index_dir_from_args(run_args: list[str]) -> str:
    for i, tok in enumerate(run_args):
        if tok == "--index-dir" and i + 1 < len(run_args):
            return run_args[i + 1]
        if tok.startswith("--index-dir="):
            return tok.split("=", 1)[1]
    return "faiss_db"


def run_experiment() -> None:
    cfg = CONFIG  # noqa: F821
    install_packages()
    disk_report()
    try:
        import torch

        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        log(f"torch {torch.__version__}, visible GPUs {gpus} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    except Exception as exc:  # noqa: BLE001
        log(f"torch probe failed: {exc!r}")

    link_data()

    # Point SRC/results -> /kaggle/working/results so every CSV & autosave checkpoint is persisted.
    work_results = WORK / "results"
    work_results.mkdir(parents=True, exist_ok=True)
    _link_replace(work_results, SRC / "results")
    log(f"results/ -> {work_results}")

    run_args = list(cfg["run_args"])
    cmd = [sys.executable, "-u", str(SRC / ENTRYPOINT), *run_args]
    (WORK / "cmd.txt").write_text(shlex.join(cmd) + "\n")
    (WORK / "SOURCE_VERSION").write_text(SOURCE_VERSION + "\n")
    log(f"$ {shlex.join(cmd)}")

    budget = T0 + float(cfg.get("max_hours", 11.5)) * 3600 - time.time()
    log_path = WORK / "stage.log"
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=SRC,
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def tee() -> None:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
                logf.flush()

        reader = threading.Thread(target=tee, daemon=True)
        reader.start()
        try:
            status = proc.wait(timeout=max(budget, 60))
        except subprocess.TimeoutExpired:
            log(f"TIME BUDGET {cfg.get('max_hours', 11.5)} h reached; stopping run")
            proc.terminate()
            try:
                proc.wait(120)
            except subprocess.TimeoutExpired:
                proc.kill()
            status = "timeout"
        reader.join(30)

    if cfg.get("save_index"):
        idx_rel = _index_dir_from_args(run_args)
        idx_src = Path(idx_rel) if Path(idx_rel).is_absolute() else (SRC / idx_rel)
        if idx_src.is_dir() and not idx_src.is_symlink():
            idx_dst = WORK / "faiss_db"
            if idx_dst.exists():
                shutil.rmtree(idx_dst)
            shutil.copytree(idx_src, idx_dst)
            log(f"saved index {idx_src} -> {idx_dst}")

    (WORK / "train.exit").write_text(f"{status}\n")
    size = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file()) / 1e9
    log(f"TRAIN_EXIT {status}; output {size:.2f} GB in {WORK}")


SOURCE_VERSION = unpack_source()
try:
    if CONFIG["mode"] != "run":  # noqa: F821
        raise RuntimeError(f"unknown mode {CONFIG['mode']!r}")  # noqa: F821
    run_experiment()
except Exception as exc:  # the kernel still completes so /kaggle/working is saved
    import traceback

    traceback.print_exc()
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "kjob_failed.txt").write_text(f"{type(exc).__name__}: {exc}\n")
    (WORK / "train.exit").write_text("1\n")
    log(f"KJOB FAILED: {type(exc).__name__}: {exc}")
