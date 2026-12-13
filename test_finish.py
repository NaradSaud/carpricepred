"""Synthetic integration test. No project data or saved scores required."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import CAT_COLS, FLAG_DTYPE_COLS, NUMERIC
from finish_project import run, predict


def test_workflow():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({c: rng.uniform(1, 15, 300) for c in NUMERIC})
    for c in FLAG_DTYPE_COLS:
        df[c] = rng.integers(0, 2, len(df))
    for c in CAT_COLS:
        df[c] = rng.choice(['A', 'B', None], len(df))
    df['price'] = 30000 - 900 * df.car_age
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / 'run'
        df.iloc[:240].to_csv(root / 'train.csv', index=False)
        df.iloc[240:].to_csv(root / 'test.csv', index=False)
        result = run(root, out, sample=200, trees=10)
        assert result['test_rows'] == 60
        assert result['test']['mae_usd'] < result['median_baseline']['mae_usd']
        assert len(pd.read_csv(out / 'validation.csv')) == 6
        df.iloc[240:].drop(columns='price').to_csv(root / 'new.csv', index=False)
        predict(out / 'model.joblib', root / 'new.csv', root / 'pred.csv')
        np.testing.assert_allclose(pd.read_csv(root / 'pred.csv').predicted_usd,
                                   pd.read_csv(out / 'predictions.csv').predicted_usd)


if __name__ == '__main__':
    test_workflow()
