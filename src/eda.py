"""Exploratory data analysis and statistical tests."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from src.config import FIGURE_DIR, NUMERIC, OUTPUT_DIR, TARGET


def _save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / name, dpi=120)
    plt.close()


def run_eda(df) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df.describe().round(2).to_csv(OUTPUT_DIR / "summary_statistics.csv")

    df[TARGET].hist(bins=30)
    plt.title("Distribution of units sold")
    _save("units_distribution.png")

    df.groupby("month")[TARGET].mean().plot(marker="o")
    plt.title("Average units sold by month")
    _save("monthly_trend.png")

    df.groupby("category")[TARGET].mean().plot.bar()
    plt.title("Average units sold by category")
    _save("category_comparison.png")

    corr = df[NUMERIC + [TARGET]].corr()
    plt.figure(figsize=(8, 6))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr)), corr.columns)
    plt.title("Correlation matrix")
    _save("correlation.png")


def statistical_tests(df) -> list[str]:
    groups = [g[TARGET] for _, g in df.groupby("category")]
    anova = stats.f_oneway(*groups)
    discounted = df.loc[df["discount_pct"] > 0, TARGET]
    full_price = df.loc[df["discount_pct"] == 0, TARGET]
    t = stats.ttest_ind(discounted, full_price, equal_var=False)
    return [
        f"ANOVA, units sold across categories: F={anova.statistic:.2f}, p={anova.pvalue:.3g}",
        f"Welch t-test, discounted vs full price: difference="
        f"{discounted.mean() - full_price.mean():.1f} units, p={t.pvalue:.3g}",
    ]
