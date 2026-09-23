"""Download the raw Amazon ESCI (Shopping Queries Dataset) files.

Source: https://github.com/amazon-science/esci-data (Apache-2.0).
Run: uv run python -m searchfunnel.data.download
"""

import shutil
import urllib.request

from searchfunnel.paths import RAW

LFS = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset"
RAW_GH = "https://raw.githubusercontent.com/amazon-science/esci-data/main/shopping_queries_dataset"

FILES = {
    "shopping_queries_dataset_examples.parquet": LFS,
    "shopping_queries_dataset_products.parquet": LFS,
    "shopping_queries_dataset_sources.csv": RAW_GH,
}


def download(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, base in FILES.items():
        dest = RAW / name
        if dest.exists() and not force:
            print(f"skip {name} (exists)")
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        print(f"downloading {name} ...")
        with urllib.request.urlopen(f"{base}/{name}") as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp.rename(dest)
        print(f"  -> {dest} ({dest.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    download()
