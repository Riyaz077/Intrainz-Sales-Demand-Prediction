"""Create a synthetic, deliberately messy sales dataset."""
import numpy as np
import pandas as pd

from src.config import RAW_PATH, SEED


def generate(n: int = 2000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    region = rng.choice(["North", "South", "East", "West"], n)
    category = rng.choice(["Electronics", "Clothing", "Grocery"], n)
    price = rng.uniform(100, 2000, n).round(2)
    discount = rng.choice([0, 5, 10, 15, 20, 30], n).astype(float)
    spend = rng.gamma(3, 1500, n).round(2)
    rating = rng.uniform(2.5, 5, n).round(1)

    units = (
        60 - 0.02 * price + 0.8 * discount + 0.004 * spend + 4 * rating
        + np.where(category == "Grocery", 15, 0)
        + np.where(dates.month >= 10, 12, 0)
        + rng.normal(0, 8, n)
    )
    df = pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "order_date": dates.strftime("%Y-%m-%d"),
        "region": region,
        "category": category,
        "unit_price": price,
        "discount_pct": discount,
        "marketing_spend": spend,
        "customer_rating": rating,
        "units_sold": units.clip(1).round(),
    })

    # Inject typical data quality problems
    for col in ["marketing_spend", "customer_rating", "region"]:
        df.loc[rng.choice(n, int(n * 0.04), replace=False), col] = np.nan
    messy = rng.choice(n, 150, replace=False)
    df.loc[messy, "region"] = df.loc[messy, "region"].str.upper() + "  "
    df.loc[rng.choice(n, 10, replace=False), "unit_price"] *= -1
    df.loc[rng.choice(n, 10, replace=False), "marketing_spend"] *= 15
    return pd.concat([df, df.sample(40, random_state=seed)], ignore_index=True)


if __name__ == "__main__":
    RAW_PATH.parent.mkdir(exist_ok=True)
    generate().to_csv(RAW_PATH, index=False)
    print(f"Saved {RAW_PATH}")
