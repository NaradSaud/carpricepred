"""Load a cleaned split and return model-ready X (features) and y (price in USD)."""
import numpy as np
import pandas as pd
from src.config import DTYPES, CAT_COLS, NUMERIC, FLAGS, ONEHOT, TARGET_ENCODE, TARGET
from src.features import add_features

FEATURES = NUMERIC + FLAGS + ONEHOT + TARGET_ENCODE

def load_xy(path):
    df = pd.read_csv(path, dtype=DTYPES)
    df = add_features(df)
    # scikit-learn expects np.nan (not pandas' pd.NA) as the missing marker in text columns
    for c in CAT_COLS:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df[FEATURES], df[TARGET]