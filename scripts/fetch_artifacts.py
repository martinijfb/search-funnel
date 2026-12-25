"""Download the demo catalog and models from the Hugging Face Hub, and check them.

Run: uv run --no-default-groups python scripts/fetch_artifacts.py
configs/demo_artifacts.json says which repo and commit, and the checksum of every file. Files that
are already here with the right checksum are not downloaded again.
"""

import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from searchfunnel.paths import CONFIGS, DEMO

MANIFEST = CONFIGS / "demo_artifacts.json"


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(manifest: dict, folder: Path) -> list[str]:
    """Names of the files that had to be downloaded."""
    files = manifest["files"]
    missing = [
        name
        for name, info in files.items()
        if not (folder / name).exists() or sha256(folder / name) != info["sha256"]
    ]
    if missing and not manifest["repo"]:
        sys.exit(
            "The demo files are not published yet. Build them from the full pipeline instead:\n"
            "  make reproduce demo-catalog"
        )
    for name in missing:
        print(f"downloading {name} ({files[name]['bytes'] / 1e6:.0f} MB)")
        path = hf_hub_download(
            manifest["repo"], name, revision=manifest["revision"], local_dir=folder
        )
        if sha256(Path(path)) != files[name]["sha256"]:
            Path(path).unlink()
            sys.exit(f"{name} has the wrong checksum, so it was deleted. Run this again.")
    return missing


if __name__ == "__main__":
    fetched = fetch(json.loads(MANIFEST.read_text()), DEMO)
    print(f"demo files are in place ({len(fetched)} downloaded)")
