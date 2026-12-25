"""The demo files: which products are in the small catalog, and what the download checks."""

import importlib.util
import json

import numpy as np
import pytest

from searchfunnel.export.demo_catalog import DOWNLOADS, pick_rows
from searchfunnel.paths import CONFIGS, DEMO, ROOT

spec = importlib.util.spec_from_file_location("fetch", ROOT / "scripts" / "fetch_artifacts.py")
fetch_artifacts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_artifacts)


def test_the_small_catalog_keeps_every_judged_product():
    judged = np.zeros(1000, dtype=bool)
    judged[[3, 500, 999]] = True
    rows = pick_rows(judged, size=50, seed=0)
    assert len(rows) == len(set(rows)) == 50
    assert {3, 500, 999} <= set(rows)
    assert (np.diff(rows) > 0).all()  # catalog order, which embeddings and ids rely on
    assert (rows == pick_rows(judged, size=50, seed=0)).all()


def manifest_for(folder, text: str, repo: str | None):
    (folder / "a.txt").write_text(text)
    digest = fetch_artifacts.sha256(folder / "a.txt")
    return {"repo": repo, "revision": "abc", "files": {"a.txt": {"sha256": digest, "bytes": 1}}}


def test_only_missing_or_changed_files_are_downloaded(tmp_path, monkeypatch):
    manifest = manifest_for(tmp_path, "good", repo="someone/demo")

    def download(repo, name, revision, local_dir):
        assert (repo, revision) == ("someone/demo", "abc")
        (local_dir / name).write_text("good")
        return str(local_dir / name)

    monkeypatch.setattr(fetch_artifacts, "hf_hub_download", download)
    assert fetch_artifacts.fetch(manifest, tmp_path) == []
    (tmp_path / "a.txt").write_text("changed")
    assert fetch_artifacts.fetch(manifest, tmp_path) == ["a.txt"]


def test_a_bad_download_is_refused_and_deleted(tmp_path, monkeypatch):
    manifest = manifest_for(tmp_path, "good", repo="someone/demo")
    path = tmp_path / "a.txt"
    path.write_text("tampered")
    monkeypatch.setattr(fetch_artifacts, "hf_hub_download", lambda *a, **k: str(path))
    with pytest.raises(SystemExit, match="wrong checksum"):
        fetch_artifacts.fetch(manifest, tmp_path)
    assert not path.exists()


def test_the_committed_manifest_lists_every_demo_file():
    manifest = json.loads((CONFIGS / "demo_artifacts.json").read_text())
    assert set(manifest["files"]) == set(DOWNLOADS)


@pytest.mark.skipif(not DEMO.exists(), reason="needs the demo files")
@pytest.mark.parametrize("name", DOWNLOADS)
def test_no_local_paths_in_the_files_that_get_published(name):
    data = (DEMO / name).read_bytes()
    assert str(ROOT).encode() not in data
    assert b"/Users/" not in data and b"/home/" not in data
