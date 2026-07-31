"""Explainability — mandatory in a regulated lender, not a nice-to-have.

Two distinct needs, often conflated:
  1. GLOBAL: what drives the model overall (governance, model risk review).
  2. LOCAL: why THIS applicant was declined -> "adverse action" reason codes.
     In many jurisdictions a declined borrower has a legal right to the main
     reasons. SHAP local values give us auditable, per-decision reason codes.

SHAP is imported lazily so the core pipeline runs even if shap isn't installed.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def global_importance(model, X: pd.DataFrame, max_samples: int = 5000):
    import shap
    Xs = X.sample(min(max_samples, len(X)), random_state=0)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xs)
    if isinstance(sv, list):      # older shap returns [class0, class1]
        sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    return (
        pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def adverse_action_reasons(model, x_row: pd.Series, top_k: int = 4) -> List[str]:
    """Return the top_k features pushing THIS applicant toward 'bad'.
    These are the human-readable decline reasons."""
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(x_row.to_frame().T)
    if isinstance(sv, list):
        sv = sv[1]
    contrib = pd.Series(np.ravel(sv), index=x_row.index)
    # Positive SHAP = pushes probability of default UP = a decline reason.
    return contrib.sort_values(ascending=False).head(top_k).index.tolist()
