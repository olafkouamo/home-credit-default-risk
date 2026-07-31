"""Decision layer — where the model becomes a business decision.

"A good model is only half the job; the cutoff is where the tradeoff gets made."
That sentence is the whole test. So we do NOT pick a threshold by maximising F1
or Youden's J (those optimise a statistical quantity nobody at the bank cares
about). We pick it by maximising expected PROFIT under explicit unit economics.

Model of a single approved loan:
    - with prob (1 - PD): it's GOOD  -> we earn   G = EAD * net_margin_rate
    - with prob   PD    : it's BAD   -> we lose    L = EAD * LGD
    E[profit | approve] = (1 - PD) * G - PD * L

We approve iff E[profit | approve] > 0, i.e.
    (1 - PD) * G - PD * L > 0
    PD < G / (G + L)                          <-- the BREAK-EVEN PD

So the "optimal" cutoff is not a magic number from an ROC curve; it falls out of
the economics. Everything above is illustrative and lives in config.yaml, owned
by Risk/Finance, not by the data scientist. That is the point we want to make.

Caveat we state out loud (and in the README): PD is estimated on the population
of *previously approved* loans (reject inference / selection bias). The cutoff is
only as trustworthy as that assumption. See README "Impact & reject inference".
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def break_even_pd(econ: dict) -> float:
    G = econ["ead"] * econ["net_margin_rate"]
    L = econ["ead"] * econ["lgd"]
    return G / (G + L)


def expected_profit_per_loan(pd_hat: np.ndarray, econ: dict) -> np.ndarray:
    G = econ["ead"] * econ["net_margin_rate"]
    L = econ["ead"] * econ["lgd"]
    return (1 - pd_hat) * G - pd_hat * L


def decision_curve(pd_hat: np.ndarray, y_true: np.ndarray, econ: dict,
                   n_grid: int = 200) -> pd.DataFrame:
    """Sweep the PD cutoff and report the risk/growth/profit tradeoff.

    For each candidate cutoff c we approve everyone with PD_hat < c and report:
      - approval_rate      (growth axis)
      - realised_bad_rate  among approved  (risk axis, uses the true label)
      - total_expected_profit  under the economics (what we optimise)
    """
    pd_hat = np.asarray(pd_hat)
    y_true = np.asarray(y_true)
    ep = expected_profit_per_loan(pd_hat, econ)

    grid = np.linspace(pd_hat.min(), pd_hat.max(), n_grid)
    rows = []
    n = len(pd_hat)
    for c in grid:
        approve = pd_hat < c
        k = approve.sum()
        if k == 0:
            continue
        rows.append({
            "cutoff_pd": c,
            "approval_rate": k / n,
            "realised_bad_rate_approved": y_true[approve].mean(),
            "total_expected_profit": ep[approve].sum(),
            "expected_profit_per_approved": ep[approve].mean(),
        })
    return pd.DataFrame(rows)


def recommend_cutoff(pd_hat: np.ndarray, y_true: np.ndarray, econ: dict) -> dict:
    """Two references: the analytical break-even PD, and the empirical
    profit-maximising cutoff on the OOF grid. In a healthy setup they agree;
    if they diverge, your probabilities are mis-calibrated -> go fix that first."""
    be = break_even_pd(econ)
    curve = decision_curve(pd_hat, y_true, econ)
    best = curve.loc[curve["total_expected_profit"].idxmax()]
    approve = pd_hat < be
    return {
        "break_even_pd": be,
        "empirical_best_cutoff_pd": float(best["cutoff_pd"]),
        "approval_rate_at_break_even": float(approve.mean()),
        "bad_rate_approved_at_break_even": float(y_true[approve].mean()) if approve.any() else float("nan"),
        "curve": curve,
    }
