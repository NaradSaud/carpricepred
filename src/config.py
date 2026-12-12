"""Feature configuration for modelling – derived from EDA (see eda.ipynb, Step 6)."""

TARGET = "price"
RANDOM_STATE = 42

NUMERIC = [
    "car_age", "mileage", "miles_per_year",
    "engine_litres", "cylinders", "n_speeds",
    "mpg_city", "mpg_hwy", "mpg_gap",
    "seller_rating", "driver_rating", "driver_reviews_num",
    "n_spec_missing",
]

FLAGS = [
    "is_turbo", "is_electric", "is_hybrid",
    "engine_missing", "mileage_missing", "no_reviews",
    "seller_rating_missing", "mpg_missing", "n_speeds_missing",
]

ONEHOT = [
    "manufacturer", "fuel_type", "drivetrain", "trans_type",
    "exterior_color", "interior_color",
    "accidents_or_damage", "one_owner", "personal_use_only",
]

TARGET_ENCODE = ["base_model", "model"]

EXCLUDED_LEAKAGE = ["price_drop", "had_price_drop"]

CAT_COLS = ["manufacturer", "model", "base_model", "fuel_type", "drivetrain",
            "trans_type", "exterior_color", "interior_color"]
FLAG_DTYPE_COLS = ["accidents_or_damage", "one_owner", "personal_use_only",
                   "is_turbo", "is_electric", "is_hybrid", "engine_missing",
                   "mileage_missing", "had_price_drop", "no_reviews",
                   "seller_rating_missing", "mpg_missing", "n_speeds_missing"]
DTYPES = {c: "string" for c in CAT_COLS} | {c: "int8" for c in FLAG_DTYPE_COLS}