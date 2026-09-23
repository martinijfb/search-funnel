"""Write experiment metrics to reports/metrics/<name>.json. Tables are built from these."""

import json
import subprocess
from datetime import UTC, datetime

from searchfunnel.paths import METRICS


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        return out.stdout.strip() or None
    except OSError:
        return None


def save_metrics(name: str, split: str, config: dict, results: dict) -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    record = {
        "name": name,
        "split": split,
        "config": config,
        "results": results,
        "git_commit": _git_commit(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (METRICS / f"{name}.json").write_text(json.dumps(record, indent=2))
