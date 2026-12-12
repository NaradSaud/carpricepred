"""Row-level feature engineering identified during EDA.
Uses only values within each row, so it is safe to apply before or after the split."""
import pandas as pd

SPEC_COLS = ["engine_litres", "cylinders", "fuel_type", "drivetrain", "trans_type"]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Sparse-listing signal: spec fields go missing together and those listings price higher (EDA Step 5)
    df["n_spec_missing"] = df[SPEC_COLS].isna().sum(axis=1).astype("int8")
    # Hybrid signature: city mpg close to / above highway mpg (EDA Step 4 – sign flip of mpg_city)
    df["mpg_gap"] = df["mpg_city"] - df["mpg_hwy"]
    return df