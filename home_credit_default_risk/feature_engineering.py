"""Features at application grain, with auditable behavioural aggregates."""
from __future__ import annotations
from typing import List
import numpy as np
import pandas as pd


def _aggregate(df, group_col, aggs, prefix):
    available = {k: v for k, v in aggs.items() if k in df.columns}
    if not available:
        return pd.DataFrame({group_col: df[group_col].drop_duplicates()})
    out = df.groupby(group_col).agg(available)
    out.columns = [f"{prefix}_{c}_{a}".upper() for c, a in out.columns]
    return out.reset_index()


def build_bureau_features(bureau, bureau_balance):
    bb = bureau_balance.copy()
    if "STATUS" in bb:
        bb["BB_DPD_FLAG"] = bb["STATUS"].astype(str).isin(list("12345")).astype(int)
    bb_agg = _aggregate(bb, "SK_ID_BUREAU", {"MONTHS_BALANCE": ["min", "size"], "BB_DPD_FLAG": ["mean", "sum"]}, "BB")
    b = bureau.merge(bb_agg, on="SK_ID_BUREAU", how="left")
    b["CREDIT_ACTIVE_BINARY"] = (b.get("CREDIT_ACTIVE", "") == "Active").astype(int)
    b["OVERDUE_FLAG"] = (pd.to_numeric(b.get("CREDIT_DAY_OVERDUE", 0), errors="coerce") > 0).astype(int)
    return _aggregate(b, "SK_ID_CURR", {
        "DAYS_CREDIT": ["mean", "min", "max"], "CREDIT_DAY_OVERDUE": ["mean", "max"],
        "AMT_CREDIT_SUM": ["sum", "mean"], "AMT_CREDIT_SUM_DEBT": ["sum", "mean"],
        "CREDIT_ACTIVE_BINARY": ["mean", "sum"], "OVERDUE_FLAG": ["mean", "sum"],
        "BB_BB_DPD_FLAG_MEAN": ["mean"], "SK_ID_BUREAU": ["count"]}, "BUREAU")


def build_previous_app_features(prev):
    d = prev.copy()
    d["WAS_REFUSED"] = (d["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    d["WAS_APPROVED"] = (d["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    d["ASK_GET_RATIO"] = d["AMT_APPLICATION"] / d["AMT_CREDIT"].replace(0, np.nan)
    return _aggregate(d, "SK_ID_CURR", {
        "WAS_REFUSED": ["mean", "sum"], "WAS_APPROVED": ["mean", "sum"],
        "ASK_GET_RATIO": ["mean", "median"], "AMT_CREDIT": ["mean"],
        "AMT_APPLICATION": ["mean", "max"], "SK_ID_PREV": ["count"]}, "PREV")


def build_installment_features(inst):
    d = inst.copy()
    for c in ["AMT_INSTALMENT", "AMT_PAYMENT"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["PAYMENT_SHORTFALL"] = (d["AMT_INSTALMENT"] - d["AMT_PAYMENT"]).clip(lower=0)
    d["PAYMENT_RATIO"] = d["AMT_PAYMENT"] / d["AMT_INSTALMENT"].replace(0, np.nan)
    d["LATE_DAYS"] = (d["DAYS_ENTRY_PAYMENT"] - d["DAYS_INSTALMENT"]).clip(lower=0)
    return _aggregate(d, "SK_ID_CURR", {
        "PAYMENT_SHORTFALL": ["mean", "sum", "max"], "PAYMENT_RATIO": ["mean", "min"],
        "LATE_DAYS": ["mean", "max"], "SK_ID_PREV": ["nunique"]}, "INST")


def add_application_domain_features(app, columns_application):
    d = app.copy()
    d["AGE_YEARS"] = (-d["DAYS_BIRTH"] / 365).round(1)
    inc = d["AMT_INCOME_TOTAL"].replace(0, np.nan)
    d["CREDIT_INCOME_RATIO"] = d["AMT_CREDIT"] / inc
    d["ANNUITY_INCOME_RATIO"] = d["AMT_ANNUITY"] / inc
    d["CREDIT_TERM"] = d["AMT_ANNUITY"] / d["AMT_CREDIT"].replace(0, np.nan)
    cols = list(dict.fromkeys([c for c in columns_application if c in d] + ["SK_ID_CURR", "AGE_YEARS", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM"]))
    if "TARGET" in d: cols.append("TARGET")
    return d[cols]


def build_feature_matrix(tables, id_col, target_col, columns_application, train_mode=True):
    app = tables["application"] if train_mode else tables["prediction"]
    df = add_application_domain_features(app, columns_application)
    for f in (build_bureau_features(tables["bureau"], tables["bureau_balance"]), build_previous_app_features(tables["previous_application"]), build_installment_features(tables["installments_payments"])):
        df = df.merge(f, on=id_col, how="left")
    df["HAS_BUREAU_HISTORY"] = df.filter(like="BUREAU_").notna().any(axis=1).astype(int)
    y = df[target_col].astype(int) if train_mode and target_col in df else None
    X = df.drop(columns=[c for c in [id_col, target_col] if c in df])
    # Stable, model-friendly encoding; missing values remain explicit.
    for c in X.select_dtypes(include=["object", "category"]).columns:
        X[c] = X[c].astype("category").cat.codes.replace(-1, np.nan)
    return X, y, list(X.columns)
