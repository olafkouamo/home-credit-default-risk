"""End-to-end runner: load -> features -> CV train -> evaluate -> decide.

Usage:
    python scripts/run_pipeline.py --config config.yaml

Produces console metrics and writes reports/metrics.json + reports/decision_curve.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from home_credit_default_risk import data_loading
from home_credit_default_risk import feature_engineering
from home_credit_default_risk import modelisation
from home_credit_default_risk import data, load_and_save_model


def main(filepath_model: str):
    data_config = data.DataConfig()
    param_distributions = data_config.param_distributions
    id_col = data_config.id_col
    target_col = data_config.target_col
    columns_application = data_config.columns_application

    print("[1/4] Loading tables for training ...")
    tables = data_loading.load_tables(data_config, train_mode=True)

    print("[2/4] Building features for training...")

    X, y, list_columns = feature_engineering.build_feature_matrix(tables=tables, id_col=id_col,
                                                              target_col=target_col,
                                                              columns_application=columns_application,
                                                              train_mode=True)

    fair_features = [feature for feature in list_columns if feature != 'CODE_GENDER']

    print("[3/4] Training (stratified CV, OOF) ...")
    fair_model, y_val_fair, preds_fair = modelisation.train_and_evaluate_xgboost(X[fair_features], y, fair_features,
                                                       param_distributions)

    print("[4/4] Save best model in pickle file for prediction purpose ...")
    load_and_save_model.save_model(fair_model, filepath_model)
   

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--filepath-model", default='../models/credit_model.pkl')
    main(p.parse_args().filepath_model)
