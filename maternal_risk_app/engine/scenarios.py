"""Scenario presets. These are INPUT combinations only - no expected risk label is stored.
The model's own predictions are what the app displays."""
from __future__ import annotations

import pandas as pd

from .features import RAW_FEATURES


def default_scenarios(reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Starting rows for the scenario table. Blood sugar values come from the dataset's own
    distribution so they are in the dataset-defined unit."""
    if reference is not None and "BS" in reference.columns and len(reference):
        bs_norm = float(reference["BS"].median())
        bs_high = float(reference["BS"].quantile(0.97))
    else:
        bs_norm, bs_high = 5.5, 7.5
    bs_norm, bs_high = round(bs_norm, 1), round(bs_high, 1)
    rows = [
        ("Normal measurements",      25, 98.6, 118,  78, bs_norm,  76),
        ("Elevated blood pressure",  25, 98.6, 150,  98, bs_norm,  76),
        ("Elevated blood sugar",     25, 98.6, 118,  78, bs_high,  76),
        ("Abnormal body temperature", 25, 101.5, 118,  78, bs_norm,  76),
        ("Unusual heart rate",       25, 98.6, 118,  78, bs_norm, 120),
        ("Multiple abnormal values", 25, 100.8, 155, 100, bs_high, 115),
    ]
    return pd.DataFrame(rows, columns=["Scenario"] + RAW_FEATURES)
