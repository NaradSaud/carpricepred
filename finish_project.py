"""Run from the repository root with the original cleaned train/test splits."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold

from src.config import RANDOM_STATE, TARGET, CAT_COLS
from src.data import load_xy, FEATURES
from src.features import add_features
from src.pipeline import make_model


def metrics(y, pred):
    return dict(rmse_usd=float(root_mean_squared_error(y, pred)),
                mae_usd=float(mean_absolute_error(y, pred)),
                r2=float(r2_score(y, pred)))


def run(data, out, sample=100000, trees=600):
    train, test = data / 'train.csv', data / 'test.csv'
    for path in (train, test):
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. Run load_clean_split.ipynb first.')
    if train.samefile(test):
        raise ValueError('Training and test files must differ.')
    X, y = load_xy(train)
    if len(X) < 50 or sample < 50 or not (np.isfinite(y) & (y > 0)).all():
        raise ValueError('Need at least 50 training rows and positive finite prices.')
    out.mkdir(parents=True, exist_ok=False)
    subset = X.sample(min(sample, len(X)), random_state=RANDOM_STATE)
    model = make_model(LGBMRegressor(random_state=RANDOM_STATE, n_jobs=2,
                                     verbosity=-1, learning_rate=0.05, subsample=0.8,
                                     subsample_freq=1, colsample_bytree=0.8,
                                     n_estimators=trees), scale=False)
    params = {'regressor__model__num_leaves': [31, 63, 127],
              'regressor__model__min_child_samples': [20, 60]}
    search = GridSearchCV(model, params, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
                          scoring={'rmse': 'neg_root_mean_squared_error',
                                   'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
                          refit=False, n_jobs=3, error_score='raise', verbose=2)
    search.fit(subset, y.loc[subset.index])
    cv = pd.DataFrame(search.cv_results_)
    cv['rmse_usd'] = -cv.mean_test_rmse
    cv['mae_usd'] = -cv.mean_test_mae
    cv.to_csv(out / 'validation.csv', index=False)
    best = cv.loc[cv.rmse_usd.idxmin()]
    model.set_params(regressor__model__n_jobs=5, **best.params).fit(X, y)
    joblib.dump(model, out / 'model.joblib', compress=3)
    Xt, yt = load_xy(test)
    if len(yt) < 2 or not (np.isfinite(yt) & (yt > 0)).all() or yt.nunique() < 2:
        raise ValueError('Test prices must be finite, positive and nonconstant.')
    if X.equals(Xt) and y.equals(yt):
        raise ValueError('Identical training and test sets.')
    pred = model.predict(Xt)
    report = dict(train_rows=len(X), cv_rows=len(subset), test_rows=len(Xt),
                  seed=RANDOM_STATE, folds=5, trees=trees, params=best.params,
                  cv_rmse_usd=float(best.rmse_usd), test=metrics(yt, pred),
                  median_baseline=metrics(yt, np.full(len(yt), y.median())))
    pd.DataFrame({'actual_usd': yt, 'predicted_usd': pred,
                  'residual_usd': yt - pred}).to_csv(out / 'predictions.csv', index=False)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (out / 'metrics.json').write_text(summary)
    print(summary)
    return report


def predict(model_path, input_path, output_path):
    # Input is a cleaned listing file. The target is optional.
    df = add_features(pd.read_csv(input_path))
    for col in CAT_COLS:
        df[col] = df[col].astype('string').astype(object).where(df[col].notna(), np.nan)
    values = joblib.load(model_path).predict(df[FEATURES])
    pd.DataFrame({'predicted_usd': values}).to_csv(output_path, index=False, mode='x')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/cleaned'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/selected'))
    parser.add_argument('--predict', type=Path, help='Cleaned, unlabelled CSV')
    parser.add_argument('--output', type=Path, default=Path('new_predictions.csv'))
    args = parser.parse_args()
    if args.predict:
        predict(args.out / 'model.joblib', args.predict, args.output)
    else:
        run(args.data, args.out)
