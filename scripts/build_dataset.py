"""Build the processed tables used by the dashboard.

    python scripts/build_dataset.py

Writes:
    data/processed/fact_items.parquet   item-level fact table (git-ignored)
    data/processed/monthly_kpis.csv     small aggregate, safe to commit
    data/processed/category_month.csv   small aggregate, safe to commit
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olist.data import PROCESSED_DIR, load_fact  # noqa: E402
from olist.metrics import category_month_panel, monthly_kpis  # noqa: E402


def main() -> None:
    fact = load_fact(rebuild=True)
    monthly_kpis(fact).to_csv(PROCESSED_DIR / "monthly_kpis.csv", index=False)
    category_month_panel(fact).to_csv(PROCESSED_DIR / "category_month.csv", index=False)
    print(f"fact_items: {len(fact):,} rows, {fact['order_id'].nunique():,} orders, "
          f"{fact['month'].min():%Y-%m} to {fact['month'].max():%Y-%m}")
    print(f"Written to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
