"""Download the detector and person-ReID weights used for the results in this repo.

    python scripts/download_models.py                 # OSNet-AIN trained on MSMT17 (default)
    python scripts/download_models.py --reid market1501

Files are saved in models/ and checked against known SHA-256 hashes.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

YOLO = {
    "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "file": "yolo11n.pt",
    "sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
}
# OSNet-AIN x1.0 weights from the torchreid model zoo
# (https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO).
REID = {
    "msmt17": {
        "drive_id": "1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal",
        "sha256": "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f",
    },
    "market1501": {
        "drive_id": "14bNFGm0FhwHEkEpYKqKiDWjLNhXywFAd",
        "sha256": "71534dc837acb70827be3cd2b8528433d17950ecabe8933a58b36af944a55e15",
    },
}
REID_FILE = "osnet_person_reid.pth"  # the path the code expects by default


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    actual = sha256(path)
    if actual != expected:
        path.unlink()
        raise SystemExit(f"Hash mismatch for {path.name}: got {actual}, expected {expected}")
    print(f"OK  {path.relative_to(ROOT)}  sha256 {actual[:12]}...")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reid", choices=sorted(REID), default="msmt17",
                        help="Dataset the OSNet weights were trained on (default: msmt17)")
    parser.add_argument("--force", action="store_true", help="Download again even if present")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)

    target = MODELS / YOLO["file"]
    if args.force or not target.is_file():
        print(f"Downloading {YOLO['file']} ...")
        with urllib.request.urlopen(YOLO["url"]) as response, target.open("wb") as out:
            shutil.copyfileobj(response, out)
    check(target, YOLO["sha256"])

    import gdown

    choice = REID[args.reid]
    target = MODELS / REID_FILE
    if args.force or not target.is_file() or sha256(target) != choice["sha256"]:
        print(f"Downloading OSNet-AIN ({args.reid}) with gdown ...")
        gdown.download(id=choice["drive_id"], output=str(target), quiet=False)
    check(target, choice["sha256"])


if __name__ == "__main__":
    main()
