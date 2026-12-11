"""Download + version the two real datasets. Requires `pip install kaggle`
and ~/.kaggle/kaggle.json credentials. Records SHA-256 checksums to
data/DATA_VERSIONS.json so dataset versions are pinned without full DVC.

Datasets:
  1. paramaggarwal/fashion-product-images-small   (~280MB, catalog + images)
  2. h-and-m-personalized-fashion-recommendations (competition: join + accept rules first)
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

RAW = Path("data/raw")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    cmds = [
        ["kaggle", "datasets", "download", "-d",
         "paramaggarwal/fashion-product-images-small", "-p", str(RAW / "fashion"), "--unzip"],
        ["kaggle", "competitions", "download", "-c",
         "h-and-m-personalized-fashion-recommendations", "-p", str(RAW / "hm")],
    ]
    for cmd in cmds:
        print("+", " ".join(cmd))
        if subprocess.call(cmd) != 0:
            sys.exit("kaggle download failed — check credentials / competition rules acceptance")

    versions = {str(p.relative_to(RAW)): sha256(p)
                for p in RAW.rglob("*") if p.is_file() and p.suffix in {".csv", ".zip"}}
    Path("data/DATA_VERSIONS.json").write_text(json.dumps(versions, indent=2))
    print(f"pinned {len(versions)} files in data/DATA_VERSIONS.json")


if __name__ == "__main__":
    main()
