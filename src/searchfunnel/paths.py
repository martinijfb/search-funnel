"""Canonical locations for data, artifacts, runs and reports."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTIFACTS = ROOT / "artifacts"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
