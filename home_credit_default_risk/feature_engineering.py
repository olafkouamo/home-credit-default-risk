"""Feature engineering.

Philosophy:
- The client is *thin-file*. In the real neobank the edge is transactional /
  behavioural data, not the application form. So we put real work into the
  behavioural tables (repayment history), and treat the application table's
  strong-but-opaque scores (EXT_SOURCE_*) with suspicion, not reverence.
- Every aggregate is per SK_ID_CURR so the grain matches the label.
- Feature names are prefixed by source table so a reviewer can trace provenance
  (and so adverse-action reason codes are readable later).
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Generic helper
# ---------------------------------------------------------------------------
def _aggregate(df: pd.DataFrame, group_col: str, aggs: dict, prefix: str) -> pd.DataFrame:
    """Group-by aggregate and flatten the column MultiIndex into readable names."""
    g = df.groupby(group_col).agg(aggs)
    g.columns = [f"{prefix}_{c[0]}_{c[1]}".upper() for c in g.columns]
    return g.reset_index()


# ---------------------------------------------------------------------------
# Behavioural tables
# ---------------------------------------------------------------------------
def build_installments_features(inst: pd.DataFrame) -> pd.DataFrame:
    """Repayment behaviour on prior Home Credit loans.

    This is the single most business-relevant table for a lender: it tells us
    whether the person *actually paid on time* before. DPD > 0 = paid late.
    """
    df = inst.copy()
    df["DPD"] = (df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]).clip(lower=0)
    df["DBD"] = (df["DAYS_INSTALMENT"] - df["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    df["PAYMENT_RATIO"] = df["AMT_PAYMENT"] / df["AMT_INSTALMENT"].replace(0, np.nan)
    df["PAYMENT_DIFF"] = df["AMT_INSTALMENT"] - df["AMT_PAYMENT"]
    df["LATE_FLAG"] = (df["DPD"] > 0).astype(int)
    df["UNDERPAID_FLAG"] = (df["PAYMENT_RATIO"] < 0.99).astype(int)

    aggs = {
        "DPD": ["mean", "max", "sum"],
        "DBD": ["mean", "max"],
        "PAYMENT_RATIO": ["mean", "min"],
        "PAYMENT_DIFF": ["mean", "max"],
        "LATE_FLAG": ["mean", "sum"],       # late-payment rate + count
        "UNDERPAID_FLAG": ["mean"],
        "AMT_PAYMENT": ["sum"],
        "NUM_INSTALMENT_NUMBER": ["count"],  # activity volume
    }
    return _aggregate(df, "SK_ID_CURR", aggs, "INST")


def build_bureau_features(bureau: pd.DataFrame, bureau_balance: pd.DataFrame) -> pd.DataFrame:
    """External credit-bureau history. For a thin-file client this is often
    sparse — which is itself informative (few/no external tradelines)."""
    bb = bureau_balance.copy()
    # STATUS in {C: closed, X: unknown, 0..5: months past due buckets}
    bb["BB_DPD_FLAG"] = bb["STATUS"].isin(["1", "2", "3", "4", "5"]).astype(int)
    bb_agg = _aggregate(
        bb, "SK_ID_BUREAU",
        {"MONTHS_BALANCE": ["min", "size"], "BB_DPD_FLAG": ["mean", "sum"]},
        "BB",
    )

    b = bureau.merge(bb_agg, on="SK_ID_BUREAU", how="left")
    b["CREDIT_ACTIVE_BINARY"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["OVERDUE_FLAG"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(int)

    aggs = {
        "DAYS_CREDIT": ["mean", "min", "max"],
        "CREDIT_DAY_OVERDUE": ["mean", "max"],
        "AMT_CREDIT_SUM": ["sum", "mean"],
        "AMT_CREDIT_SUM_DEBT": ["sum", "mean"],
        "CREDIT_ACTIVE_BINARY": ["mean", "sum"],
        "OVERDUE_FLAG": ["mean", "sum"],
        "BB_BB_DPD_FLAG_MEAN": ["mean"],
        "SK_ID_BUREAU": ["count"],   # number of external tradelines
    }
    # Some columns may not exist if the merge produced NaN-only; guard with intersection.
    aggs = {k: v for k, v in aggs.items() if k in b.columns}
    return _aggregate(b, "SK_ID_CURR", aggs, "BUREAU")


def build_previous_app_features(prev: pd.DataFrame) -> pd.DataFrame:
    """Prior applications to Home Credit: approval/refusal behaviour."""
    df = prev.copy()
    df["WAS_REFUSED"] = (df["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    df["WAS_APPROVED"] = (df["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    df["ASK_GET_RATIO"] = df["AMT_APPLICATION"] / df["AMT_CREDIT"].replace(0, np.nan)

    aggs = {
        "WAS_REFUSED": ["mean", "sum"],
        "WAS_APPROVED": ["mean", "sum"],
        "ASK_GET_RATIO": ["mean"],
        "AMT_CREDIT": ["mean"],
        "AMT_APPLICATION": ["mean", "max"],
        "SK_ID_PREV": ["count"],
    }
    aggs = {k: v for k, v in aggs.items() if k in df.columns}
    return _aggregate(df, "SK_ID_CURR", aggs, "PREV")


# ---------------------------------------------------------------------------
# Application-level domain features
# ---------------------------------------------------------------------------
def add_application_domain_features(app: pd.DataFrame,
                                    columns_application: List) -> pd.DataFrame:
    df = app.copy()
    # Convert age from negative days to years for readability
    df['AGE_YEARS'] = (-df['DAYS_BIRTH'] / 365).round(1)

    inc = df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / inc
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / inc
    df["CREDIT_TERM"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"].replace(0, np.nan)
    created_columns = ["SK_ID_CURR", "CREDIT_INCOME_RATIO", "CREDIT_TERM", 
                       "ANNUITY_INCOME_RATIO", 'AGE_YEARS']
    if "TARGET" in df.columns:
        phase_1_features = columns_application + created_columns + ["TARGET"]
    else:
        phase_1_features = columns_application + created_columns
    return df[phase_1_features]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build_feature_matrix(tables: dict, id_col: str, target_col: str,
                         columns_application: List, train_mode: bool = True):
    """Return (X, y, feature_names). One row per SK_ID_CURR.
    Parameters:
    ----------
        tables: dict containing the source DataFrames
        id_col: name of the unique identifier column (e.g., "SK_ID_CURR")
        target_col: name of the target column (e.g., "TARGET")
        columns_application: list of columns to use from the application data
        train_mode: bool, True if the data contains the target (training phase)

     Returns:
     --------
        X: DataFrame of features
        y: Series of the target (or None if train_mode=False)
        feature_names: list of feature/column names

    """
    if train_mode:
        app = add_application_domain_features(tables["application"], columns_application)
    else:
        app = add_application_domain_features(tables["prediction"], columns_application)

    bureau_f = build_bureau_features(tables["bureau"], tables["bureau_balance"])
    prev_f = build_previous_app_features(tables["previous_application"])

    df = app.merge(bureau_f, on=id_col, how="left") \
            .merge(prev_f, on=id_col, how="left")

    # Coverage flags: "did this client have ANY behavioural history?" is itself a
    # feature for a thin-file population.
    # df["HAS_INSTALMENT_HISTORY"] = df["INST_NUM_INSTALMENT_NUMBER_COUNT"].notna().astype(int)
    df["HAS_BUREAU_HISTORY"] = df.filter(like="BUREAU_").notna().any(axis=1).astype(int)

    drop = [c for c in [id_col, target_col] if c in df.columns]

    if train_mode and target_col in df.columns:
        y = df[target_col].astype(int)
    else:
        y=None

    X = df.drop(columns=drop)

    # Encode object columns deterministically (factorize -> integer codes).
    for c in X.select_dtypes(include=["object"]).columns:
        X[c] = pd.factorize(X[c])[0]

    return X, y, list(X.columns)
