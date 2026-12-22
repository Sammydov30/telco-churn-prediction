"""Schema + preprocessing tests for the Telco churn pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    load_data, split_xy, build_preprocessor, tenure_band,
    NUMERIC, CATEGORICAL, TARGET,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"


def test_dataset_present_and_shaped():
    df = pd.read_csv(DATA)
    assert len(df) > 7000
    assert {"customerID", "Churn", "Contract", "tenure",
            "TotalCharges"}.issubset(df.columns)


def test_totalcharges_coerced_no_nan():
    df = load_data()
    assert df["TotalCharges"].dtype.kind == "f"
    assert df["TotalCharges"].isna().sum() == 0


def test_target_is_binary():
    df = load_data()
    assert set(df[TARGET].unique()) <= {0, 1}
    assert 0.1 < df[TARGET].mean() < 0.5  # ~26% churn


def test_preprocessor_outputs_no_nan():
    df = load_data()
    X, y = split_xy(df)
    pre = build_preprocessor()
    Xt = pre.fit_transform(X, y)
    arr = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    assert not np.isnan(arr).any()
    assert arr.shape[0] == len(df)


def test_feature_columns_exist():
    df = load_data()
    for col in NUMERIC + CATEGORICAL:
        assert col in df.columns


def test_tenure_band_labels():
    bands = tenure_band(pd.Series([0, 6, 18, 36, 70]))
    assert list(bands) == ["0-12m", "0-12m", "13-24m", "25-48m", "60m+"]
