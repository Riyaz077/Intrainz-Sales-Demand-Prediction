"""Data cleaning and preprocessing."""
import numpy as np
import pandas as pd


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["region"] = df["region"].str.strip().str.title()
    df["region"] = df["region"].fillna("Unknown")

    # A negative price is impossible: treat it as missing
    df.loc[df["unit_price"] <= 0, "unit_price"] = np.nan

    # Cap extreme marketing spend using the IQR rule
    q1, q3 = df["marketing_spend"].quantile([0.25, 0.75])
    df["marketing_spend"] = df["marketing_spend"].clip(upper=q3 + 3 * (q3 - q1))

    df["month"] = df["order_date"].dt.month
    df = df.dropna(subset=["order_date", "units_sold"])
    # Remaining numeric gaps are filled inside the model pipeline,
    # so that test data never influences the training values.
    return df.reset_index(drop=True)
