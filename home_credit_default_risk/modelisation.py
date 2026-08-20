"""Training, validation and decision policy for credit risk."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve, confusion_matrix


def decision_curve(y_true, proba, thresholds=None, cost_fn=5.0, cost_fp=1.0, profit_tp=0.0):
    """Expected utility table; replace costs with business-approved values."""
    thresholds = np.linspace(.01, .99, 99) if thresholds is None else thresholds
    rows = []
    y = np.asarray(y_true)
    for t in thresholds:
        pred = np.asarray(proba) >= t
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({"threshold": t, "approval_rate": pred.mean(), "bad_rate_approved": y[pred].mean() if pred.any() else np.nan,
                     "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                     "utility": profit_tp * tp - cost_fn * fn - cost_fp * fp})
    return pd.DataFrame(rows)


def train_and_evaluate_xgboost(X, y, features, param_distributions, n_iter=3):
    X = X[features].copy().replace([np.inf, -np.inf], np.nan)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    base = xgb.XGBClassifier(random_state=42, eval_metric="auc", tree_method="hist", n_jobs=2,
                             subsample=.8, colsample_bytree=.8)
    search = RandomizedSearchCV(base, param_distributions, n_iter=n_iter, scoring="roc_auc", cv=3,
                                random_state=42, n_jobs=1, verbose=0)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    p = model.predict_proba(X_val)[:, 1]
    print(f"ROC-AUC={roc_auc_score(y_val,p):.4f} | PR-AUC={average_precision_score(y_val,p):.4f} | Brier={brier_score_loss(y_val,p):.4f}")
    curve = decision_curve(y_val, p)
    best = curve.loc[curve.utility.idxmax()]
    print(f"Cutoff illustratif={best.threshold:.2f}, approval={best.approval_rate:.1%}, utility={best.utility:.1f}")
    return model, y_val, p
