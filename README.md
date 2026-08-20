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

# Production-readiness notes

## Credit model
- Label: `TARGET=1`, payment difficulties in `application_train.csv`.
- Grain: one row per `SK_ID_CURR`; all joins are pre-application history.
- Behavioural features: bureau + bureau_balance, previous applications, and installment repayment aggregates (shortfall, payment ratio, lateness).
- Validation: stratified holdout for this baseline; before launch, use an out-of-time split and repeated/temporal monitoring. Report ROC-AUC, PR-AUC, Brier/calibration, bad rate by score decile, and confidence intervals.
- Observed baseline run: ROC-AUC 0.7270, PR-AUC 0.2079, Brier 0.0695. These are validation estimates, not a guarantee.

## Decision policy
The probability is not the decision. Select the cutoff with an explicit expected-value table using approved values for loss on a default, margin on a good loan, funding/operational costs and customer harm. Use three bands: approve, manual review, decline. Recalibrate probabilities before using economic loss. The current script's `0.16` is an illustrative validation cutoff only and must not be treated as a production risk appetite.

## Fraud is separate
`TARGET` contains credit performance, not fraud. Do not call a high credit score a fraud decision. 
I add 
```python
    df_test["FRAUD_REVIEW"] = "NO_FRAUD_LABEL_IN_DATA"
```
to explicitly indicate that the prediction file does not contain any fraud decision actually calculated.
This refers to the fact that:

- TARGET measures the credit default risk;
- no column in the dataset provides a confirmed fraud label;
- it would therefore be incorrect to deduce fraud directly from the default score.
The column produced in predicted_data.csv is thus a documentary placeholder, not a fraud model. It indicates:
no fraud review has been performed, as no fraud label or score is available in the data.
However, for a clean production version, I probably would not keep this column with a constant value.
The fraud score should be built separately using signals such as:

- reuse of the same device or phone number;
- velocity of applications;
- identity inconsistencies;
- linked addresses or accounts;
- chargebacks and abuse confirmations;
- unusual transactional behaviors.

Similarly, this line:

```
python
cutoff = 0.16
```
is a credit default threshold, not a fraud threshold. It corresponds to the illustrative cutoff obtained on the validation sample. It should not be interpreted as a rule.
The cutoff must be adjusted according to the bank's business objectives. For example, if the bank has excess liquidity, it can afford to lower this cutoff to expand credit access to more customers. Conversely, if liquidity is limited, the bank will need to increase this cutoff to grant credit only to borrowers with a very high probability of repayment.

## Fairness, governance and impact
- Test approval, referral, bad rate, calibration and error rates by legally permitted protected groups and thin-file coverage bands; investigate proxy variables and intersectional groups.
- Maintain feature lineage, point-in-time availability, model/version hashes, reason codes, adverse-action explanations, access controls, retention limits and a champion/challenger process.
- Measure a randomized holdout or phased rollout: approval and funded-loan rate, incremental good borrowers, default/loss, fraud loss, unit economics, time to decision, complaints and appeals. Monitor drift, PSI, calibration, bad rate and population mix with alert thresholds and rollback criteria.

