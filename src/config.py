from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw_sales.csv"
CLEAN_PATH = ROOT / "data" / "clean_sales.csv"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

TARGET = "units_sold"
NUMERIC = ["unit_price", "discount_pct", "marketing_spend", "customer_rating", "month"]
CATEGORICAL = ["region", "category"]
SEED = 42
