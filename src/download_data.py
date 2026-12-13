"""Download the TrashNet dataset (real photos of waste items) from its public GitHub repo.

Source: https://github.com/garythung/trashnet (MIT licence, Gary Thung and Mindy Yang, Stanford CS 229).
2,527 photos in 6 classes: cardboard, glass, metal, paper, plastic, trash.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
DEST = Path(__file__).resolve().parent.parent / "data" / "trashnet"


def main() -> None:
    if DEST.exists() and any(DEST.rglob("*.jpg")):
        print(f"Data already in {DEST}")
        return
    print("Downloading TrashNet (about 43 MB)...")
    with urllib.request.urlopen(URL, timeout=120) as r:
        blob = r.read()
    DEST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if name.startswith("__MACOSX") or not name.lower().endswith(".jpg"):
                continue
            target = DEST / Path(name).relative_to("dataset-resized")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
    print(f"Saved {sum(1 for _ in DEST.rglob('*.jpg'))} images to {DEST}")


if __name__ == "__main__":
    sys.exit(main())
