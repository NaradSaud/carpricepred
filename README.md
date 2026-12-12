# Car Price Prediction Using Machine Learning

## Project Overview

This project aims to predict used-car prices using supervised machine learning regression techniques. It investigates how vehicle characteristics, including manufacturer, model, mileage, vehicle age, engine specifications and ownership history, influence market prices.

The project compares multiple regression algorithms to identify the most suitable model for accurate used-car price prediction.

## Academic Information

- University: York St John University
- Programme: MSc Data Science
- Module: LDS7003M – Artificial Intelligence and Machine Learning
- Project Type: Group Project
- Academic Year: 2026/2027

## Group Members

- Sasis Kumar Chaudhary
- Narad Saud
- Himal Thadrai

## Project Objectives

- Explore and preprocess the used-car dataset.
- Identify important factors affecting vehicle prices.
- Perform feature engineering and feature selection.
- Develop and compare six regression models.
- Apply five-fold cross-validation.
- Optimise model performance through hyperparameter tuning.
- Evaluate the selected model using unseen test data.
- Save the trained model for future predictions.

## Dataset Description

The dataset contains used-car listings collected from Cars.com in April 2023 and published on Kaggle.

Dataset source: [Used Cars Dataset – Kaggle](https://www.kaggle.com/datasets/andreinovikov/used-cars-dataset)

| Description | Details |
|---|---:|
| Original records | 762,091 |
| Original columns | 20 |
| Removed records | 12,798 |
| Cleaned records | 749,293 |
| Cleaned columns | 34 |
| Data retained | 98.32% |
| Training records | 599,434 |
| Testing records | 149,859 |
| Target variable | Price (USD) |
| Problem type | Regression |

The original dataset is stored in compressed format as `cars.csv.gz`.

## Technologies and Libraries

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- LightGBM
- SciPy
- Joblib
- Jupyter Notebook
- Git and GitHub

## Project Structure

| File or Directory | Description |
|---|---|
| cars.csv.gz | Original compressed dataset |
| notebook/load_clean_split.ipynb | Data cleaning and splitting |
| notebook/eda.ipynb | Exploratory data analysis |
| notebook/modelling.ipynb | Model development and comparison |
| Final_Evaluation.ipynb | Final model evaluation and results |
| src/config.py | Feature configuration |
| src/data.py | Data loading |
| src/features.py | Feature engineering |
| src/pipeline.py | Machine learning preprocessing pipeline |
| figures/ | Exploratory analysis and model comparison graphs |
| logs/ | Data cleaning records |
| artifacts/selected/ | Trained model and evaluation outputs |
| prepare_data.py | Dataset preparation |
| finish_project.py | Hyperparameter tuning and final training |
| verify_results.py | Model and metric verification |
| diagnostics.py | Model performance visualisation |
| test_finish.py | Automated workflow testing |
| example_listings.csv | Example prediction inputs |
| requirements-final.txt | Required Python dependencies |
| FINAL_RUN.md | Detailed execution instructions |

## 1. Data Cleaning and Preprocessing

The following preprocessing techniques were applied:

- Removal of duplicate and near-duplicate records.
- Removal of invalid and out-of-scope observations.
- Identification and treatment of missing values.
- Standardisation of categorical variables.
- Extraction of numerical engine specifications.
- Standardisation of fuel type, transmission and drivetrain.
- Normalisation of vehicle colours.
- Conversion of relevant attributes into numerical formats.

## 2. Exploratory Data Analysis (EDA)

Exploratory data analysis was conducted to understand the distribution of vehicle prices and relationships between independent variables and the target variable.

The analysis includes:

- Car price distribution
- Manufacturer-wise price comparison
- Vehicle depreciation analysis
- Mileage and price relationships
- Engine specifications and price relationships
- Correlation analysis
- Missing-value analysis
- Vehicle history analysis

### Car Price Distribution

![Car Price Distribution](figures/01_price_distribution.png)

### Vehicle Depreciation

![Vehicle Depreciation](figures/06_depreciation_curve.png)

### Mileage vs Price

![Mileage vs Price](figures/07_mileage_vs_price.png)

### Correlation Heatmap

![Correlation Heatmap](figures/17_correlation_heatmap.png)

## 3. Feature Engineering and Selection

Additional features were created to improve the predictive capability of the machine learning models.

| Feature | Description |
|---|---|
| car_age | Age of the vehicle |
| miles_per_year | Estimated annual mileage |
| base_model | Base vehicle model |
| engine_litres | Engine displacement |
| cylinders | Number of engine cylinders |
| mpg_city | City fuel efficiency |
| mpg_hwy | Highway fuel efficiency |
| mpg_gap | Difference between city and highway fuel efficiency |
| n_spec_missing | Number of missing vehicle specifications |

Missing-value indicators were also created.

The variables `price_drop` and `had_price_drop` were excluded from model training to reduce the risk of target leakage.

## 4. Data Splitting

The cleaned dataset was divided into training and testing sets using an 80:20 ratio.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 80% | 599,434 |
| Testing | 20% | 149,859 |
| Total | 100% | 749,293 |

A random state of 42 was used for reproducibility.

## 5. Machine Learning Models

Six regression models were developed and compared against a median baseline.

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Support Vector Regression (Nyström approximation)
5. Random Forest Regression
6. LightGBM Regression

The preprocessing pipeline incorporates numerical imputation, categorical encoding, feature scaling where appropriate and logarithmic target transformation.

## 6. Model Evaluation

Five-fold cross-validation was performed using a sample of 100,000 training records.

The following evaluation metrics were used:

- MAE – Mean Absolute Error
- RMSE – Root Mean Squared Error
- R² – Coefficient of Determination
- MAPE – Mean Absolute Percentage Error
- RMSLE – Root Mean Squared Logarithmic Error

### Initial Cross-Validation Results

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| LightGBM | 2,737.14 | 6,126.26 | 0.921 |
| Random Forest | 2,731.99 | 6,257.33 | 0.917 |
| SVR (Nyström) | 3,684.58 | 7,920.83 | 0.868 |
| Ridge Regression | 4,215.44 | 9,564.40 | 0.808 |
| Linear Regression | 4,215.62 | 9,564.46 | 0.808 |
| Lasso Regression | 4,216.49 | 9,564.63 | 0.808 |
| Median Baseline | 13,603.86 | 22,236.18 | -0.040 |

![Model Comparison](figures/20_model_comparison.png)

LightGBM achieved the lowest cross-validation RMSE and highest R² score. Therefore, it was selected for further hyperparameter optimisation.

## 7. Hyperparameter Tuning

GridSearchCV was applied to LightGBM using five-fold cross-validation.

Six hyperparameter configurations were evaluated, resulting in 30 model fits during the final grid search.

### Optimal Hyperparameters

| Hyperparameter | Selected Value |
|---|---:|
| n_estimators | 600 |
| learning_rate | 0.05 |
| num_leaves | 127 |
| min_child_samples | 20 |
| subsample | 0.8 |
| subsample_freq | 1 |
| colsample_bytree | 0.8 |
| random_state | 42 |

### Performance Before and After Tuning

| Metric | Before Tuning | After Tuning |
|---|---:|---:|
| CV MAE ($) | 2,737.14 | 2,638.14 |
| CV RMSE ($) | 6,126.26 | 5,989.40 |
| CV R² | 0.921 | 0.924 |

Hyperparameter tuning improved the cross-validation performance of the LightGBM model.

## 8. Final Model Results

The optimised LightGBM model was trained using all 599,434 training records and evaluated on 149,859 held-out testing records.

| Evaluation Metric | LightGBM | Median Baseline |
|---|---:|---:|
| MAE ($) | 2,387.14 | 13,564.29 |
| RMSE ($) | 5,315.60 | 22,209.49 |
| R² | 0.9404 | -0.0411 |

The final LightGBM model explains approximately 94.04% of the variation in held-out vehicle listing prices.

The model achieved an average absolute prediction error of approximately $2,387.

### Final Model Diagnostics

![Final Model Diagnostics](artifacts/selected/diagnostics.png)

## 9. Saved Model and Outputs

The following files are available inside `artifacts/selected/`.

| File | Purpose |
|---|---|
| model.joblib | Trained LightGBM pipeline |
| metrics.json | Final evaluation metrics |
| predictions.csv | Actual and predicted prices |
| validation.csv | Hyperparameter tuning results |
| diagnostics.png | Model performance visualisation |

## 10. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/sasischaudhary/carpricepred.git
cd carpricepred
```

### Step 2: Create a virtual environment

Using Python 3.12:

```bash
python3.12 -m venv venv
```

Activate the environment on macOS or Linux:

```bash
source venv/bin/activate
```

Activate the environment on Windows:

```powershell
venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements-final.txt
```

### Step 4: Prepare the dataset

```bash
python prepare_data.py
```

This generates the cleaned dataset and training and testing files.

### Step 5: Reproduce model training

```bash
python finish_project.py --out artifacts/reproduction
```

A separate output directory preserves the existing trained model and evaluation results.

### Step 6: Verify the saved model

```bash
python verify_results.py
```

### Step 7: Predict prices for new vehicle listings

```bash
python finish_project.py --predict example_listings.csv --output estimates.csv
```

The predicted vehicle prices will be saved in `estimates.csv`.

New prediction inputs must follow the cleaned feature structure provided in `example_listings.csv`.

## 11. Notebook Execution Order

For step-by-step analysis, execute the notebooks in the following order:

1. [Data Cleaning and Splitting](notebook/load_clean_split.ipynb)
2. [Exploratory Data Analysis](notebook/eda.ipynb)
3. [Model Development and Comparison](notebook/modelling.ipynb)
4. [Final Evaluation](Final_Evaluation.ipynb)

Run the first three notebooks from the notebook directory and the final evaluation notebook from the repository root.

## 12. Limitations

- The dataset represents vehicle listings collected in April 2023.
- Vehicle listing prices may differ from actual transaction prices.
- High-value vehicles generally have larger absolute prediction errors.
- Market conditions and vehicle prices may change over time.
- Cross-validation was performed on a sample of the training dataset.
- The same held-out test split was evaluated during two experimental runs. Model selection was based on cross-validation scores.

## 13. Future Work

- Incorporate more recent vehicle pricing datasets.
- Evaluate model performance using independent future-period data.
- Explore additional ensemble learning algorithms.
- Apply SHAP analysis to improve model interpretability.
- Develop an interactive web application for vehicle price prediction.
- Implement model monitoring and periodic retraining.

## 14. Conclusion

This project demonstrates the effectiveness of supervised machine learning techniques in predicting used-car listing prices.

Among the evaluated models, LightGBM achieved the strongest overall performance based on cross-validation RMSE and R².

Following hyperparameter optimisation and final training, the selected model achieved an R² score of 0.9404, an MAE of $2,387.14 and an RMSE of $5,315.60 on the held-out test dataset.

The results demonstrate the potential of machine learning to support data-driven vehicle pricing decisions.

## References and Resources

- [Used Cars Dataset – Kaggle](https://www.kaggle.com/datasets/andreinovikov/used-cars-dataset)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [NumPy Documentation](https://numpy.org/)
- [Matplotlib Documentation](https://matplotlib.org/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

## Academic Purpose

This project was developed as part of the MSc Data Science programme at York St John University for academic and research purposes.
