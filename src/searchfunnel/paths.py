"""Canonical locations for data, artifacts, runs and reports."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTIFACTS = ROOT / "artifacts"
RUNS = ROOT / "runs"
CONFIGS = ROOT / "configs"
DEMO = ARTIFACTS / "demo"  # the small catalog and models behind `make demo`
LTR = ARTIFACTS / "ltr"  # candidate lists, feature tables and ranker models
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
