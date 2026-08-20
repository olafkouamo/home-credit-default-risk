"""End-to-end runner: load -> features -> CV train -> evaluate -> decide.

Usage:
    python scripts/run_pipeline.py --config config.yaml

Produces console metrics and writes reports/metrics.json + reports/decision_curve.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from home_credit_default_risk import data_loading, feature_engineering
from home_credit_default_risk import data, load_and_save_model


def main(filepath_model: str):
    data_config = data.DataConfig()
    param_distributions = data_config.param_distributions
    id_col = data_config.id_col
    target_col = data_config.target_col
    columns_application = data_config.columns_application

    print("[1/3] Loading tables for prediction ...")
    tables = data_loading.load_tables(data_config, train_mode=False)

    print("[2/3] Building features for prediction...")

    X_test, y, list_columns = feature_engineering.build_feature_matrix(tables=tables, id_col=id_col,
                                                              target_col=target_col,
                                                              columns_application=columns_application,
                                                              train_mode=False)

    fair_features = [feature for feature in list_columns if feature != 'CODE_GENDER']

    
    print("[3/3] Load best model in pickle file and applies it on predict dataset ...")
    model = load_and_save_model.load_model(filepath_model)
    y_pred_test = model.predict_proba(X_test[fair_features])[:, 1]
    df_test = tables["prediction"][[id_col] + columns_application].copy()
    df_test["PREDICT_PROBA"] = y_pred_test
    # Credit decision is deliberately separate from the model score. The cutoff
    # must be approved from a utility / risk appetite analysis, not chosen by AUC.
    cutoff = 0.16
    df_test["CREDIT_DECISION"] = np.where(df_test["PREDICT_PROBA"] < cutoff, "APPROVE", "REFER_OR_DECLINE")
    df_test["FRAUD_REVIEW"] = "NO_FRAUD_LABEL_IN_DATA"
    df_test.to_csv(os.path.join(data_config._base_path, "predicted_data.csv"), index=False)

   

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--filepath-model", default='../models/credit_model_test.pkl')
    main(p.parse_args().filepath_model)
