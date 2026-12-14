from src.cleaning import clean
from src.generate_data import generate


def test_clean_fixes_quality_problems():
    df = clean(generate(500))
    assert not df.duplicated().any()
    assert not (df["unit_price"] <= 0).any()
    assert set(df["region"]) <= {"North", "South", "East", "West", "Unknown"}
