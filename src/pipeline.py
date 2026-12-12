"""Leakage-free preprocessing + model wrapper. Every step that learns a statistic
(median, categories, target means, scaling) is fitted on the training fold only."""
import numpy as np
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from src.config import NUMERIC, FLAGS, ONEHOT, TARGET_ENCODE, CAT_COLS, RANDOM_STATE

ONEHOT_TEXT = [c for c in ONEHOT if c in CAT_COLS]        # text columns that can be missing
ONEHOT_HIST = [c for c in ONEHOT if c not in CAT_COLS]    # history columns coded -1/0/1, never missing

# TargetEncoder's internal cross-fitting: newer scikit-learn (>=1.9) takes a CV splitter,
# older versions (1.3-1.8) take shuffle/random_state arguments.
_SK = tuple(int(p) for p in SKLEARN_VERSION.split(".")[:2])
_TE_CV = ({"cv": KFold(5, shuffle=True, random_state=RANDOM_STATE)} if _SK >= (1, 9)
          else {"cv": 5, "shuffle": True, "random_state": RANDOM_STATE})

def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    scaler = StandardScaler() if scale else "passthrough"
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", scaler),
    ])
    text_onehot = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=50, sparse_output=False)),
    ])
    hist_onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    target_enc = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encode", TargetEncoder(target_type="continuous", smooth="auto", **_TE_CV)),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    return ColumnTransformer([
        ("num",    numeric,     NUMERIC),
        ("onehot", text_onehot, ONEHOT_TEXT),
        ("hist",   hist_onehot, ONEHOT_HIST),
        ("target", target_enc,  TARGET_ENCODE),
        ("flags",  "passthrough", FLAGS),
    ], verbose_feature_names_out=False)

def make_model(estimator, scale: bool = True) -> TransformedTargetRegressor:
    """Preprocessing + estimator, trained on log(1+price), predicting in USD."""
    return TransformedTargetRegressor(
        regressor=Pipeline([("pre", make_preprocessor(scale)), ("model", estimator)]),
        func=np.log1p, inverse_func=np.expm1,
    )