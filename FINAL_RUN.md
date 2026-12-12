# Used-car prices | Final evaluation

This extension targets sasischaudhary/carpricepred at 8f628b2. The complete archive includes the compressed source dataset, generated splits, original notebooks and figures, final scripts, fitted model and verified outputs. The smaller GitHub update contains only added files. Extract it into the repository root. It uses the existing cars.csv.gz and src modules. Review before committing. No credentials are needed to run locally.

## Inspect results

Open Final_Evaluation.ipynb in the repository root. It has saved outputs. The artifacts/selected directory contains metrics.json, validation.csv, model.joblib, predictions.csv and diagnostics.png. Dollar residuals equal the listed price minus the prediction. Negative validation scores in columns beginning with split are scikit-learn loss conventions. Use rmse_usd and mae_usd for positive error values.

## Reproduce

Use Python 3.12 and a virtual environment. On macOS LightGBM may also need libomp. Run from the project root.

    python -m pip install -r requirements-final.txt
    python test_finish.py
    python prepare_data.py
    python finish_project.py --out artifacts/reproduction

The synthetic test exercises the code independently. The preparation step runs the original cleaning notebook from its expected directory and regenerates the cleaned CSVs. Training refuses to overwrite an existing output directory. To check and plot a new run:

    python -c "from verify_results import verify; verify('artifacts/reproduction')"
    python -c "from pathlib import Path; from diagnostics import draw; draw(Path('artifacts/reproduction'))"

To verify the packaged run after preparing splits, run python verify_results.py. In Colab, extract the full ZIP first and change into the carpricepred folder. Open the evaluation notebook and use the pinned package versions for model reload. Only load trusted joblib files.

## Predict on new listings

    python finish_project.py --predict example_listings.csv --output estimates.csv

The example contains five test rows without prices or price drops. Replace it with cleaned listings using the same schema. Do not use unprocessed Cars.com fields. The command writes one USD estimate per row, preserving order. Use a new output filename for each invocation.

## Experimental design

The original modelling notebook compares six models to a median baseline. The extension focuses on LightGBM because it had the lowest cross-validated RMSE. We sampled 100,000 training listings with seed 42 and applied shuffled five-fold validation. The final grid varied leaf count (31, 63, 127) and minimum rows per leaf (20, 60). It kept 600 trees, learning rate 0.05, and the original 80% row and feature sampling. Imputation and encodings fit within each training fold. The model predicts log(1 + price), transformed back to USD before scoring. Feature selection excludes price_drop and had_price_drop.

An initial four-candidate run used default sampling and generated a separate test report automatically. Its validation scores are in preliminary_cv.csv. The original notebook's sampling was restored before the final run, based on code review. Selection used mean validation RMSE only. The same held-out split was scored twice, so an independent future-period evaluation is advisable. The data represent advertised prices in April 2023. A random split does not measure performance on future sales.
