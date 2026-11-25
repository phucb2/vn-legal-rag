#!/usr/bin/env python3
"""
Quick entrypoint to run experiments using uv:
    uv run run_experiment.py --help
"""
import os

# Avoid macOS OpenMP runtime collision between torch and faiss-cpu
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from assignment.cli import main

if __name__ == "__main__":
    main()

