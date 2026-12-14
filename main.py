"""Run the full pipeline: data -> cleaning -> EDA -> statistics -> models -> report."""
import pandas as pd

from src.cleaning import clean
from src.config import CLEAN_PATH, OUTPUT_DIR, RAW_PATH, TARGET
from src.eda import run_eda, statistical_tests
from src.generate_data import generate
from src.model import train_models


def main() -> None:
    if not RAW_PATH.exists():
        RAW_PATH.parent.mkdir(exist_ok=True)
        generate().to_csv(RAW_PATH, index=False)
    raw = pd.read_csv(RAW_PATH)
    df = clean(raw)
    df.to_csv(CLEAN_PATH, index=False)

    run_eda(df)
    tests = statistical_tests(df)
    results, best, importance = train_models(df)

    by_month = df.groupby("month")[TARGET].mean()
    by_category = df.groupby("category")[TARGET].mean()
    report = "\n".join([
        "# Business Insights Report",
        "", "Data: synthetic sales records.", "",
        f"- Rows: {len(raw)} raw, {len(df)} after cleaning",
        f"- Best month by average units: {by_month.idxmax()} ({by_month.max():.1f})",
        f"- Best category: {by_category.idxmax()} ({by_category.max():.1f})",
        f"- Strongest drivers: {', '.join(importance.index[:3])}",
        "", "## Statistical tests", *[f"- {t}" for t in tests],
        "", "## Model comparison", "```", results.to_string(index=False), "```",
        f"Selected model: {best}",
    ])
    (OUTPUT_DIR / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
