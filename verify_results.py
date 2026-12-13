"""Check saved scores and repeat predictions without access to target or price drops."""
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from finish_project import predict
from src.data import FEATURES

def verify(out):
    out = Path(out)
    report = json.loads((out / 'metrics.json').read_text())
    cv = pd.read_csv(out / 'validation.csv')
    assert len(cv) == 6 and np.isclose(cv.rmse_usd.min(), report['cv_rmse_usd'])
    assert not set(FEATURES).intersection({'price','price_drop','had_price_drop'})
    frame = pd.read_csv(out / 'predictions.csv')
    test = pd.read_csv('data/cleaned/test.csv')
    assert len(test) == len(frame) == report['test_rows']
    np.testing.assert_allclose(test.price, frame.actual_usd)
    err = test.price - frame.predicted_usd
    np.testing.assert_allclose(frame.residual_usd, err, atol=1e-7)
    m = report['test']
    np.testing.assert_allclose([m['mae_usd'],m['rmse_usd'],m['r2']],
        [err.abs().mean(),np.sqrt((err**2).mean()),1-(err**2).sum()/((test.price-test.price.mean())**2).sum()])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        test.drop(columns=['price','price_drop','had_price_drop']).to_csv(root/'new.csv',index=False)
        predict(out/'model.joblib',root/'new.csv',root/'pred.csv')
        np.testing.assert_allclose(pd.read_csv(root/'pred.csv').predicted_usd,frame.predicted_usd,atol=1e-5)
    print(f"Verified metrics and reloaded model predictions for {len(test):,} listings.")

if __name__ == '__main__':
    verify('artifacts/selected')
