# Used Car Price Prediction

A complete supervised-regression project that predicts the listing price of a used car from its attributes. It covers data cleaning, exploratory data analysis (EDA), feature engineering, a leakage-free preprocessing pipeline, comparison of seven models with 5-fold cross-validation, recursive feature elimination, hyperparameter tuning, statistical significance testing, a one-time test-set evaluation and SHAP explainability.

**Final model:** tuned LightGBM, 20 features, trained on 599,434 cars.

| Test-set metric (149,859 unseen cars) | Value |
| --- | --- |
| R² | **0.944** (95% CI 0.934–0.952) |
| MAPE (mean absolute % error) | **7.8%** (95% CI 7.7–7.9%) |
| Median absolute % error | 5.5% |
| MAE | **$2,307** |
| RMSE | $5,171 |
| Cars priced within ±10% / ±20% | **75.0% / 93.9%** |

---

## Contents

1. [Problem](#1-problem)
2. [Dataset](#2-dataset)
3. [Repository structure](#3-repository-structure)
4. [Setup](#4-setup)
5. [How to reproduce](#5-how-to-reproduce)
6. [Data cleaning](#6-data-cleaning)
7. [Feature engineering](#7-feature-engineering)
8. [Exploratory data analysis](#8-exploratory-data-analysis)
9. [Preprocessing pipeline](#9-preprocessing-pipeline)
10. [Model comparison](#10-model-comparison)
11. [Feature selection](#11-feature-selection)
12. [Hyperparameter tuning](#12-hyperparameter-tuning)
13. [Final evaluation](#13-final-evaluation)
14. [Explainability (SHAP)](#14-explainability-shap)
15. [Using the saved model](#15-using-the-saved-model)
16. [Applications and ethics](#16-applications-and-ethics)
17. [Limitations and future work](#17-limitations-and-future-work)
18. [References](#18-references)

---

## 1. Problem

The used car market suffers from information asymmetry: sellers know far more about a car than buyers. A reliable, data-driven reference price helps:

- **Buyers** avoid overpaying.
- **Sellers and dealers** price stock competitively.
- **Lenders and insurers** value loan collateral and insured vehicles.

**Objective:** predict a car's listing price in US dollars (a continuous target, so a supervised regression task) and explain which factors drive that price.

---

## 2. Dataset

| Item | Detail |
| --- | --- |
| Source | [Used Cars Dataset – Kaggle (A. Novikov)](https://www.kaggle.com/datasets/andreinovikov/used-cars-dataset), scraped from cars.com |
| Collected | April 2023 |
| Size | 762,091 rows × 20 columns |
| Target | `price` (USD) |
| Features | manufacturer, model, year, mileage, engine, transmission, drivetrain, fuel_type, mpg, exterior_color, interior_color, accidents_or_damage, one_owner, personal_use_only, seller_name, seller_rating, driver_rating, driver_reviews_num, price_drop |

A full description of each column is in [`notebook/aboutDataSet.md`](notebook/aboutDataSet.md).

**The data is not stored in this repository** (`data/` is in `.gitignore`). Download it from Kaggle and place the CSV at `data/raw/cars.csv`.

**Limitations of the data:** listing prices, not final sale prices; US dealer listings only; a single 2023 snapshot; no information on vehicle condition.

---

## 3. Repository structure

```
carpricepred/
├── data/                         # not tracked – created locally
│   ├── raw/cars.csv              # Kaggle download
│   └── cleaned/                  # created by load_clean_split.ipynb
│       ├── cars_clean.csv
│       ├── train.csv             # 80% (599,434 cars)
│       └── test.csv              # 20% (149,859 cars)
├── figures/                      # all EDA and modelling figures (PNG)
├── logs/
│   ├── cleaning_log.csv          # rows/columns after every cleaning step
│   └── selected_features.json    # feature sets chosen by RFE
├── models/
│   └── lgbm_final.joblib         # final trained pipeline (preprocessing + LightGBM)
├── notebook/
│   ├── aboutDataSet.md           # column descriptions
│   ├── load_clean_split.ipynb    # 1. load, clean, engineer row-level features, split
│   ├── eda.ipynb                 # 2. exploratory data analysis (training set only)
│   └── modelling.ipynb           # 3. pipeline, CV, RFE, tuning, test evaluation, SHAP
├── src/
│   ├── config.py                 # feature lists and dtypes
│   ├── features.py               # row-level engineered features (n_spec_missing, mpg_gap)
│   ├── data.py                   # load_xy(): load a split as model-ready X, y
│   ├── pipeline.py               # make_preprocessor(), make_model()
│   ├── logger.py, exception.py   # logging and custom exception helpers
│   └── components/               # placeholders for a future modular training pipeline
├── requirements.txt
├── setup.py
└── README.md
```

---

## 4. Setup

Python **3.11** is recommended (scikit-learn 1.3 or newer is required for `TargetEncoder`).

```bash
git clone https://github.com/NaradSaud/carpricepred.git
cd carpricepred

python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt   # also installs the project itself (-e .)
```

Then download the dataset from Kaggle and save it as `data/raw/cars.csv`.

---

## 5. How to reproduce

Run the three notebooks in order from inside the `notebook/` folder (all paths are relative to it).

| Order | Notebook | What it does | Main outputs |
| --- | --- | --- | --- |
| 1 | `load_clean_split.ipynb` | Cleans the raw data, parses text into features, splits 80/20 | `data/cleaned/*.csv`, `logs/cleaning_log.csv` |
| 2 | `eda.ipynb` | Exploratory analysis on the training set only | Figures 1–19 |
| 3 | `modelling.ipynb` | Pipeline, model comparison, RFE, tuning, final model, test evaluation, SHAP | Figures 20–29, `logs/selected_features.json`, `models/lgbm_final.joblib` |

> In the first cell of `load_clean_split.ipynb`, set the raw data path to `"../data/raw/cars.csv"` if it still points to an absolute path.

Approximate run times on a laptop: cleaning and EDA a few minutes each; modelling about 1–1.5 hours in total, most of it hyperparameter tuning.

---

## 6. Data cleaning

Every rule in this stage is a fixed, row-level rule (no statistics learned from the data), so it is safe to apply before the train/test split.

| Step | Rows |
| --- | --- |
| Raw data | 762,091 |
| Exact duplicates removed | −9,145 |
| Near-duplicates removed (same used car relisted, identical mileage ≥ 1,000) | −465 |
| Out-of-scope or invalid rows removed | −3,188 |
| **Clean dataset** | **749,293** |

Out-of-scope or invalid rows included:

- **Pre-1990 cars** (3,072): collector vehicles whose prices rise with age, the opposite of normal depreciation.
- **Placeholder prices**: under $1,000 (e.g. $1, or $259–$399 monthly lease amounts) and over $500,000 (e.g. $1,000,000,000).
- **Impossible mileage**: 999,999 odometer placeholders, over 500,000 miles, or over 100,000 miles per year.

Other notable fixes:

- Text standardised (whitespace, placeholder strings such as "–" converted to missing).
- `seller_name` dropped (privacy and data minimisation; 18,254 dealer names).
- 1,057 zero-mileage readings on pre-2022 cars converted to missing rather than deleted.
- Toyota's fuel code **"B"** decoded from model names as hybrid (1,086 cars) or hydrogen fuel cell (23); Prius Prime and RAV4 Prime relabelled as plug-in hybrids (1,488); 2021+ Sienna and Venza labelled hybrid.
- 164 known EVs (I-PACE, e-tron, MX-30, E-Transit) mislabelled as gasoline corrected to electric.

Removing the placeholder prices reduced the standard deviation of price from **$1.98M to $21.8k**, while the median stayed at about $27,988.

The full step-by-step log is in [`logs/cleaning_log.csv`](logs/cleaning_log.csv).

---

## 7. Feature engineering

| Source | Engineered features |
| --- | --- |
| `engine` (6,903 text formats) | `engine_litres`, `cylinders`, `is_turbo`, `is_electric`, `is_hybrid` (EVs set to 0 litres / 0 cylinders) |
| `transmission` (1,313 spellings) | `trans_type` (Automatic / CVT / Manual), `n_speeds` |
| `drivetrain` (32 variants) | FWD / RWD / AWD / 4WD |
| `fuel_type` (35 spellings) | Gasoline, Diesel, Flex, Hybrid, Plug-in Hybrid, Electric, Other |
| `mpg` ("39-38") | `mpg_city`, `mpg_hwy`, `mpg_gap` (city − highway; a hybrid signature) |
| `year`, `mileage` | `car_age` (2023 − year), `miles_per_year` |
| `model` (10,769 names) | `base_model` (666 values, e.g. "Toyota RAV4") |
| Colours (7,675 / 4,673 names) | 12 base colours |
| Missing values | Flags: `mileage_missing`, `engine_missing`, `mpg_missing`, `n_speeds_missing`, `seller_rating_missing`, `no_reviews`, plus `n_spec_missing` |
| `price_drop` | Excluded from modelling (partly mirrors the price itself and is unavailable for a new listing) |

---

## 8. Exploratory data analysis

All EDA uses the **training set only**. Key findings:

| # | Finding | Evidence |
| --- | --- | --- |
| 1 | Price is strongly right-skewed; a log transform makes it roughly symmetric | Skewness 4.06 → −0.14; kurtosis 38.1 → 0.95 |
| 2 | Cars lose about **10.2% of their value per year**, 37% in the first three years | Log-linear fit of median price by age |
| 3 | Mileage has a non-linear effect with a price floor (~$9k beyond 150k miles) | Binned medians |
| 4 | Age × mileage interaction and a selection effect: old cars with < 10k miles are collector cars ($59,280 at 6–7 years) | Age–mileage heatmap |
| 5 | Naive comparisons are confounded by age: one-owner premium 45.4% → 3.8%; accident penalty 27.0% → 10.0% | Within-age-band comparison |
| 6 | Model identity explains most price variance, but 76% of model names have fewer than 30 cars | η²: model 0.76, base_model 0.53, manufacturer 0.17 |
| 7 | Depreciation differs by fuel and brand: diesel 9.1%/yr vs flex 17.4%; Tesla 6.3% vs Lincoln 15.3% | Per-group log-linear fits |
| 8 | Two redundant feature pairs: litres ↔ cylinders (ρ 0.92, VIF 9.8) and mpg city ↔ highway (ρ 0.93) | Spearman, VIF, partial correlation |
| 9 | Missingness is mostly structural: EVs, plug-in hybrids and heavy-duty diesels lack mpg; CVTs lack a gear count | Within-age missingness tests, crosstabs |

| | |
| --- | --- |
| ![Price distribution](figures/01_price_distribution.png) | ![Depreciation curve](figures/06_depreciation_curve.png) |
| ![Age × mileage heatmap](figures/08_age_mileage_heatmap.png) | ![Vehicle history within age](figures/13_history_within_age.png) |

---

## 9. Preprocessing pipeline

To prevent data leakage, every step that learns from the data is inside a scikit-learn `Pipeline` and is refitted on the training portion of each cross-validation fold ([`src/pipeline.py`](src/pipeline.py)).

```
TransformedTargetRegressor  (train on log(1 + price), predict in USD)
└── Pipeline
    ├── ColumnTransformer
    │   ├── numeric:   SimpleImputer(median) → StandardScaler*
    │   ├── one-hot:   SimpleImputer("Missing") → OneHotEncoder(min_frequency=50)
    │   ├── history:   OneHotEncoder (accidents / one_owner / personal_use: -1/0/1)
    │   ├── target:    SimpleImputer("Missing") → TargetEncoder(smooth="auto", cross-fitted) → StandardScaler*
    │   └── flags:     passthrough
    └── model
* scaling only for linear models and SVR
```

- **Imputation:** median for numeric columns, a "Missing" category for text.
- **Encoding:** one-hot for low-cardinality columns; cross-fitted, smoothed target encoding for `model` and `base_model`.
- **Target transform:** models learn log(1 + price); all metrics are reported in dollars.
- **Validation:** 5-fold cross-validation on a 100,000-car random sample of the training set (same sample and folds for every model). The test set was used only once, at the end.

---

## 10. Model comparison

Seven models from four families, evaluated with 5-fold CV (mean over folds):

| Model | RMSLE | MAPE | R² | RMSE | MAE |
| --- | --- | --- | --- | --- | --- |
| **LightGBM** | **0.132** | **9.0%** | **0.921** | **$6,126** | $2,737 |
| Random Forest | 0.140 | 9.3% | 0.917 | $6,257 | $2,732 |
| SVR (RBF, Nyström approximation) | 0.163 | 11.5% | 0.868 | $7,921 | $3,685 |
| Ridge (α = 1) | 0.184 | 13.0% | 0.808 | $9,564 | $4,215 |
| Linear Regression | 0.184 | 13.0% | 0.808 | $9,564 | $4,216 |
| Lasso (α = 0.0005) | 0.186 | 13.1% | 0.808 | $9,565 | $4,216 |
| Median baseline | 0.578 | 52.8% | −0.04 | $22,236 | $13,604 |

- Tree ensembles outperform linear models, as the EDA's non-linear patterns predicted.
- Ridge equals Linear Regression, so the linear models are limited by bias (their straight-line form), not overfitting.
- Exact RBF SVR on a 20k subsample scored MAPE 11.2% vs 12.3% for the Nyström version; SVR remained behind the tree models either way.

![Model comparison](figures/20_model_comparison.png)

---

## 11. Feature selection

Three methods were compared:

1. **Recursive feature elimination with LightGBM** at the original-feature level, with 5-fold CV at every step and the **one-standard-error rule** to choose the size.
2. **scikit-learn `RFECV` with Ridge** on the encoded columns.
3. **Permutation importance** on held-out data.

RFE reduced the feature set from **33 to 20** with no meaningful loss (CV RMSLE 0.1336 vs a best of 0.1334). All 20 selected features received 3 of 3 votes. The dropped features were the missing-value flags, `is_electric`, `is_hybrid`, `n_spec_missing`, colours, `one_owner` and `personal_use_only`. Ridge kept almost all columns (101 of 103), so linear models and SVR use all 33 features.

The selected sets are saved in [`logs/selected_features.json`](logs/selected_features.json).

![RFE curve](figures/21_rfe_curve.png)

---

## 12. Hyperparameter tuning

| Model | Method | RMSLE before → after | MAPE before → after |
| --- | --- | --- | --- |
| **LightGBM (20 features)** | RandomizedSearchCV, 30 settings | 0.132 → **0.128** | 9.0% → **8.6%** |
| Random Forest (20 features) | RandomizedSearchCV, 10 settings | 0.140 → 0.139 | 9.3% → 9.3% |
| SVR (exact, 20k sample) | GridSearchCV, C × γ | 0.162 → 0.155 | 11.2% → 10.7% |
| Ridge | GridSearchCV, 13 α values | 0.184 → 0.184 | 13.0% → 13.0% |

**Best LightGBM settings:** `learning_rate=0.0207`, `n_estimators=1452`, `num_leaves=255`, `min_child_samples=10`, `subsample=0.606`, `colsample_bytree=0.583`, `reg_lambda=0.0149`.

- **Boundary check:** several best values sat at the edge of the search range, so it was extended (up to 3,000 trees and 511 leaves). Validation error did not improve while the train–validation gap grew from 0.051 to 0.081, confirming the original setting.
- **Significance:** a corrected paired t-test (Nadeau & Bengio, 2003) on the fold scores shows tuned LightGBM beats tuned Random Forest, default LightGBM and Ridge on 5 of 5 folds (p < 0.001 for each).

---

## 13. Final evaluation

The tuned LightGBM was retrained on all 599,434 training cars and evaluated **once** on the 149,859-car test set (see the table at the top). Test scores are better than CV scores because the final model trained on about 7.5 times more data than each CV fold (80,000 cars); the test set was never used for any modelling decision. Confidence intervals come from 500 bootstrap resamples of the test set.

---

## 14. Explainability (SHAP)

SHAP values (TreeExplainer) on 5,000 test cars show the strongest price drivers are **model**, **car_age** and **mileage**, followed by base_model, manufacturer, drivetrain and engine_litres. This matches the EDA, RFE and permutation-importance rankings.

Example: a 4-year-old Nissan Armada SL with 76,013 miles was predicted at **$29,999** (actual listing $35,288) from an average-car baseline of $27,430; the waterfall plot shows each feature's contribution.

| | |
| --- | --- |
| ![SHAP importance](figures/26_shap_importance.png) | ![SHAP waterfall](figures/29_shap_waterfall.png) |

---

## 15. Using the saved model

`models/lgbm_final.joblib` contains the full fitted pipeline (imputation, encoding and LightGBM), so it takes raw feature columns and returns prices in dollars.

```python
import sys
sys.path.append("..")            # when running from notebook/

import joblib
from src.data import load_xy

model = joblib.load("../models/lgbm_final.joblib")
X_test, y_test = load_xy("../data/cleaned/test.csv")
predicted_prices = model.predict(X_test)     # USD
```

New cars must be passed through the same cleaning and feature engineering as the training data (`load_clean_split.ipynb` and `src/features.add_features`).

> Only load `.joblib` / `.pkl` files you created or trust: unpickling can run arbitrary code.

---

## 16. Applications and ethics

**Applications:** instant trade-in valuations for dealers, fair-price flags on marketplaces, collateral valuation for lenders and insurers, and depreciation insights for buyers and researchers.

| Risk | Mitigation |
| --- | --- |
| **Privacy:** scraped data containing dealer names | Seller names dropped (data minimisation); no personal data used; academic use only |
| **Bias:** rare models and EVs have few training examples, so predictions may be less accurate | Report error by segment; flag low-confidence predictions |
| **Over-reliance and misuse** (e.g. under-paying a seller) | Show a price range, explain predictions with SHAP, keep a human in the loop, show buyer and seller the same valuation |
| **Drift:** a 2023 snapshot | Monitor errors over time and retrain regularly |

---

## 17. Limitations and future work

- Predicts **listing** prices, not transaction prices.
- No data on condition, location or service history, which matter most for cheap and old cars.
- US market, April 2023 only.
- Future work: add condition and location data, prediction intervals (quantile regression), error analysis by segment, and a scheduled retraining pipeline (the `src/components/` modules are placeholders for this).

---

## 18. References

- Akerlof, G. A. (1970). The market for “lemons”: quality uncertainty and the market mechanism. *Quarterly Journal of Economics*, 84(3), 488–500.
- Bergstra, J. & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281–305.
- Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*.
- Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
- Williams, C. K. I. & Seeger, M. (2001). Using the Nyström method to speed up kernel machines. *NeurIPS*.
- Novikov, A. (2023). Used Cars Dataset. Kaggle. https://www.kaggle.com/datasets/andreinovikov/used-cars-dataset