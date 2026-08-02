# Home Credit Default Risk
This repository contains an implementation of predictive modeling techniques for the Home Credit Default Risk dataset, aimed at assessing the creditworthiness of loan applicants. The project builds and evaluates machine learning models to predict whether an individual will repay a loan or default.

# Project Description
This project tackles the problem of credit risk prediction based on the Home Credit Default Risk dataset made available by Kaggle. The objective is to identify customers who are likely to default on their loan repayments, helping financial institutions to improve their risk management and loan approval process.

The repository includes:

Data exploration and preprocessing
Feature engineering
Machine learning model training and evaluation
Prediction on test data

## Dataset
The dataset used is from the Kaggle competition: Home Credit Default Risk. It contains various tables with information on loan applications, previous loans, credit bureau data, and more.

### Main files used:

- [application_train.csv] (#application_train.csv) - Main training data with loan application records.
- [application_test.csv] (#application_test.csv) - Test set for which predictions are made.
- [previous_application.csv] (#previous_application.csv) - Previous loans contracted by cleints
- [bureau_balance.csv] (#bureau_balance.csv) - Monthly balances of previous credits in Credit Bureau.
- [bureau.csv] (#bureau.csv) -  All client's previous credits provided by other financial institutions that were reported to Credit Bureau

# Installation
Clone the repository:

```bash
git clone https://github.com/olafkouamo/home-credit-default-risk.git
cd home-credit-default-risk
```
Create a Python virtual environment (optional but recommended):


```bash
uv venv --python 3.12
source .venv/bin/activate
```

intall require dependencies

```bash
pip instal -r requirements.txt
```

# Usage
Place the dataset files (downloaded from Kaggle) into the data/ directory or update the paths in your scripts accordingly. In this projects put the dataset in **home-credit-default-risk/data** 
Run the main notebook or scripts for exploratory data analysis and modeling,
```bash
jupyter notebook notebooks/credit_scoring.ipynb
```

# Modeling Approach
The project involves the following steps:

- **Exploratory Data Analysis (EDA)**: Understand the distribution of variables and detect missing values or imbalanced classes.
- **Feature Engineering**: Create new variables from existing data and aggregate information from related tables.
- **Data Preprocessing**: Handle missing values, encode categorical variables, and scale features if necessary.
- **Model Training**: Use machine learning algorithms like LightGBM, XGBoost, or Random Forest to build predictive models.
- **Evaluation**: Metrics such as ROC-AUC are used to evaluate model performance.
- **Prediction**: Generate predictions for the test set and prepare submission for Kaggle competition.

# STEP BY STEP MODELISATION

## Loading data and config file
```python 
from home_credit_default_risk import data_loading, data
data_config = data.DataConfig()

tables = data_loading.load_tables(data_config, train_mode=True)
param_distributions = data_config.param_distributions
id_col = data_config.id_col
target_col = data_config.target_col
columns_application = data_config.columns_application
```

## Launch the feature engineering
```python 
from home_credit_default_risk import feature_engineering

X, y, list_columns = feature_engineering.build_feature_matrix(tables=tables, id_col=id_col,
                                                              target_col=target_col,
                                                              columns_application=columns_application,
                                                              train_mode=True)
```

## Modelisation and save best model
```python
model_final, y_val_final, preds_final = modelisation.train_and_evaluate_xgboost(X, y, list_columns,
                                                       param_distributions)
from home_credit_default_risk import load_and_save_model
filepath_model = '../models/credit_model.pkl'
load_and_save_model.save_model(model_final, filepath_model)

```
We can also use bash mode to launch training. 
```bash
cd scripts
python run_training.py
```
## Prediction on application_test dataset

```python
model = load_and_save_model.load_model(filepath_model)
tables_prediction = data_loading.load_tables(config, train_mode=False)
X_test, y, list_columns = feature_engineering.build_feature_matrix(tables=tables_prediction, id_col=id_col,
                                                              target_col=target_col,
                                                              columns_application=columns_application,
                                                              train_mode=False)
y_pred_test = model.predict_proba(X_test[fair_features])[:, 1]
df_test = tables_prediction["prediction"][[id_col] + columns_application]
df_test["PREDICT_PROBA"] = y_pred_test
df_test.to_csv(os.path.join(data_config._base_path, "predicted_data.csv"))

```
In bash mode
```bash
cd scripts
python run_prediction.py
```
It creates a CSV file named predicted_data.csv from application_test.csv by selecting certain columns and adding a column for the scoring probability. 

# Results
Initial experiments demonstrate that gradient boosting models  provide robust predictive performance on this dataset.
The results are more comment in the notebook **credit_scoring.ipynb**.

# References
- **Kaggle Home Credit Default Risk Competition**
- **XGBoost Documentation**