"""Download the Olist Brazilian E-Commerce dataset from Kaggle into data/raw/.

Option A (recommended): kagglehub, no manual unzip
    pip install kagglehub
    python scripts/download_data.py

    Needs Kaggle credentials: either ~/.kaggle/kaggle.json or the env vars
    KAGGLE_USERNAME and KAGGLE_KEY (Kaggle > Settings > API > Create New Token).

Option B (manual):
    Download the zip from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
    and extract all CSV files into data/raw/.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olist.data import RAW_DIR, check_raw_files  # noqa: E402

DATASET = "olistbr/brazilian-ecommerce"


def main() -> None:
    if not check_raw_files():
        print(f"All raw files already present in {RAW_DIR}")
        return
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run `pip install kagglehub`, or download the zip manually "
                 "(see the docstring of this file).")
    path = Path(kagglehub.dataset_download(DATASET))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for csv in path.rglob("*.csv"):
        shutil.copy2(csv, RAW_DIR / csv.name)
        print("copied", csv.name)
    missing = check_raw_files()
    if missing:
        sys.exit(f"Still missing: {missing}")
    print(f"Done. Raw data in {RAW_DIR}")


if __name__ == "__main__":
    main()
