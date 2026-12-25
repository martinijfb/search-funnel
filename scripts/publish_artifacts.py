"""Record the demo files' checksums, and upload the files to the Hugging Face Hub.

  uv run python scripts/publish_artifacts.py manifest              # checksums only, no network
  uv run python scripts/publish_artifacts.py upload <user>/<repo>  # makes a PUBLIC repo
Uploading needs `uv run hf auth login` first.
Both write configs/demo_artifacts.json, which `make demo` reads. Commit it afterwards.
"""

import json
import sys

from fetch_artifacts import MANIFEST, sha256

from searchfunnel.export.demo_catalog import DOWNLOADS
from searchfunnel.paths import DEMO

CARD = """---
license: apache-2.0
tags: [product-search, learning-to-rank]
---
# Search Funnel: demo catalog and models

Files behind `make demo` in https://github.com/martinijfb/search-funnel.

- `products.parquet`: {rows:,} products (US English) from the
  [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache 2.0): every
  product judged for a test query, plus random ones. Not the full catalog.
- `dense/emb.f16.npy`: their embeddings, in the same order.
- `models/encoder.onnx`: `BAAI/bge-small-en-v1.5` (MIT), fine-tuned on ESCI.
- `models/cross_encoder.onnx`: `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache 2.0), fine-tuned
  on ESCI.
- `models/l1.onnx`, `models/l2.onnx`: LightGBM rankers, converted to ONNX.
"""


def write_manifest(repo: str | None, revision: str | None) -> None:
    files = {
        name: {"sha256": sha256(DEMO / name), "bytes": (DEMO / name).stat().st_size}
        for name in DOWNLOADS
    }
    manifest = {"repo": repo, "revision": revision, "files": files}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{MANIFEST.name}: {sum(f['bytes'] for f in files.values()) / 1e6:.0f} MB, repo {repo}")


def upload(repo: str) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=False, exist_ok=True)
    card = CARD.format(rows=pq.read_metadata(DEMO / "products.parquet").num_rows)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
    commit = api.upload_folder(repo_id=repo, folder_path=DEMO, allow_patterns=list(DOWNLOADS))
    write_manifest(repo, commit.oid)


if __name__ == "__main__":
    if sys.argv[1] == "manifest":
        write_manifest(None, None)
    elif sys.argv[1] == "upload":
        upload(sys.argv[2])
