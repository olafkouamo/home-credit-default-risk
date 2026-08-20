"""Load the Home Credit tables.

We deliberately keep loading dumb and explicit. No magic. If a file is missing
we fail loudly rather than silently training on half the data.
"""
from __future__ import annotations

import os
from typing import Dict

import pandas as pd


def _read(path: str, **kwargs) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing file: {path}\n"
            "Download the Home Credit Default Risk dataset from Kaggle and place "
            "the CSVs in the data/ directory (see README)."
        )
    return pd.read_csv(path, **kwargs)


def load_tables(data_config, train_mode=True) -> Dict[str, pd.DataFrame]:
    """Load every table we use. Returns a dict keyed by logical name.

    Note on leakage: TARGET is defined at *application time*. Every behavioural
    table we join (bureau, previous_application, installments) describes events
    that happened *before* the current application, so joining them does not leak
    the future. We do NOT touch application_test.csv or any post-decision data.
    """
    base = data_config._base_path


    tables = {}
    if train_mode:
        tables["application"] = _read(os.path.join(base, data_config._train_application))
    else:
        tables["prediction"] = _read(os.path.join(base, data_config._predict_application))

    for key in ["bureau", "bureau_balance", "previous_application", "installments_payments"]:
        tables[key] = _read(os.path.join(base, getattr(data_config, f"_{key}")))
    return tables
