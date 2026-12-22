"""Model-quality gate: a baseline pipeline must clear ROC-AUC 0.80.

Kept light (one LogisticRegression fit) so CI stays fast; the full model
battle lives in src/train.py.
"""
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.features import load_data, split_xy, build_preprocessor
from src.train import lift_analysis


def _fit_predict():
    df = load_data()
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    pipe = Pipeline([("pre", build_preprocessor()),
                     ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    return y_te.to_numpy(), proba


def test_quality_gate_auc():
    y_te, proba = _fit_predict()
    assert roc_auc_score(y_te, proba) >= 0.80


def test_targeting_beats_random():
    y_te, proba = _fit_predict()
    lift = lift_analysis(y_te, proba, top_frac=0.20)
    # a useful model captures far more than 20% of churners in its top 20%
    assert lift["capture_rate"] > 0.40
    assert lift["lift"] > 1.5
