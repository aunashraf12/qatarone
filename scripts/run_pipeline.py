#!/usr/bin/env python3
"""Rebuild the whole dataset from the raw snapshots in data/raw/ (offline), or refresh from the web.

    python scripts/run_pipeline.py                 # offline rebuild from data/raw/*
    python scripts/run_pipeline.py --refresh       # re-download catalog + re-crawl (needs network to *.gov.qa)
    python scripts/run_pipeline.py --embeddings    # also (re)build vector indexes
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script: str, *args: str) -> None:
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / script), *args])
    if r.returncode != 0:
        sys.exit(f"{script} failed with exit code {r.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--embeddings", action="store_true")
    a = ap.parse_args()
    run("ingest_official_catalog.py", *(["--fetch"] if a.refresh else []))
    run("discover_sources.py", *(["--fetch-sitemap", "--crawl", "--refresh"] if a.refresh else []))
    run("enrich_services.py")
    run("build_dependency_graph.py")
    if a.embeddings:
        run("build_embeddings.py")
    run("validate_dataset.py")
    run("evaluate_retrieval.py")
    run("evaluate_scenarios.py")
    run("generate_coverage_doc.py")


if __name__ == "__main__":
    main()
