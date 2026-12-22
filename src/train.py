"""Train + compare churn models, explain them, and turn scores into a plan.

Flow: EDA -> 5-fold CV model battle (LogReg / RandomForest / XGBoost)
-> fit the winner -> test once -> permutation + SHAP explanation
-> lift/targeting + cost-benefit (retention offer vs customer lifetime value).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

from src.features import (
    load_data, split_xy, build_preprocessor, tenure_band, TARGET,
)

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "images"
MODELS = ROOT / "models"

# --- business assumptions (stated up front, easy to change) --------------- #
MONTHLY_MARGIN = 2000      # ₦ gross margin per retained customer / month
HORIZON_MONTHS = 24        # how far ahead we value a saved customer
OFFER_COST = 5000          # ₦ one-off retention offer to a targeted customer
OFFER_SUCCESS = 0.30       # fraction of true churners the offer actually saves
CLV = MONTHLY_MARGIN * HORIZON_MONTHS


def eda(df: pd.DataFrame) -> None:
    print("=" * 64, "\nEDA\n" + "=" * 64)
    print(f"customers: {len(df):,}   churn rate: {df[TARGET].mean():.3f}")
    print("\nchurn rate by contract:")
    print(df.groupby("Contract")[TARGET].mean().sort_values(ascending=False).round(3))
    print("\nchurn rate by tenure band:")
    print(df.assign(band=tenure_band(df["tenure"]))
            .groupby("band", observed=True)[TARGET].mean().round(3))
    print("\nchurn rate by payment method:")
    print(df.groupby("PaymentMethod")[TARGET].mean().sort_values(ascending=False).round(3))


def model_battle(X, y, pre) -> pd.DataFrame:
    print("\n" + "=" * 64, "\nMODEL BATTLE (5-fold CV, ROC-AUC)\n" + "=" * 64)
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="auc",
            random_state=42, n_jobs=-1),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows = []
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        rows.append({"model": name, "cv_auc_mean": scores.mean(),
                     "cv_auc_std": scores.std()})
        print(f"  {name:20s} AUC {scores.mean():.4f} ± {scores.std():.4f}")
    return pd.DataFrame(rows).set_index("model").sort_values(
        "cv_auc_mean", ascending=False)


def lift_analysis(y_true: np.ndarray, proba: np.ndarray, top_frac=0.20) -> dict:
    """What fraction of all churners sit in the top `top_frac` of risk scores?"""
    order = np.argsort(proba)[::-1]
    n_top = int(len(proba) * top_frac)
    top_idx = order[:n_top]
    churners_total = y_true.sum()
    churners_captured = y_true[top_idx].sum()
    capture = churners_captured / churners_total
    base = top_frac
    return {
        "top_frac": top_frac, "n_top": n_top,
        "capture_rate": float(capture),
        "lift": float(capture / base),
        "churners_captured": int(churners_captured),
        "churners_total": int(churners_total),
    }


def main() -> dict:
    IMAGES.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = load_data()
    eda(df)

    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)

    pre = build_preprocessor()
    board = model_battle(X_tr, y_tr, pre)
    best_name = board.index[0]
    print(f"\nWinner by CV AUC: {best_name}")

    best_clf = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="auc",
            random_state=42, n_jobs=-1),
    }[best_name]

    pipe = Pipeline([("pre", build_preprocessor()), ("clf", best_clf)])
    pipe.fit(X_tr, y_tr)
    proba_te = pipe.predict_proba(X_te)[:, 1]
    test_auc = roc_auc_score(y_te, proba_te)
    print("\n" + "=" * 64, f"\nTEST ({best_name})\n" + "=" * 64)
    print(f"test ROC-AUC: {test_auc:.4f}")
    print(classification_report(y_te, (proba_te >= 0.5).astype(int),
                                target_names=["stay", "churn"]))

    # --- explanation: permutation importance --------------------------- #
    print("=" * 64, "\nEXPLAINABILITY\n" + "=" * 64)
    feat_names = pipe.named_steps["pre"].get_feature_names_out()
    perm = permutation_importance(
        pipe, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1)
    imp = (pd.Series(perm.importances_mean, index=X_te.columns)
           .sort_values(ascending=False))
    print("permutation importance (top 8, by raw feature):")
    print(imp.head(8).round(4))
    _plot_importance(imp.head(10))

    shap_note = _shap_summary(pipe, X_tr, X_te, best_name)

    # --- business output: lift + cost-benefit -------------------------- #
    print("=" * 64, "\nBUSINESS OUTPUT\n" + "=" * 64)
    lift = lift_analysis(y_te.to_numpy(), proba_te, top_frac=0.20)
    print(f"Targeting the top 20% riskiest ({lift['n_top']} customers) reaches "
          f"{lift['capture_rate']*100:.1f}% of all churners "
          f"({lift['churners_captured']}/{lift['churners_total']}) "
          f"— {lift['lift']:.2f}x lift over random calling.")

    econ = _cost_benefit(y_te.to_numpy(), proba_te, top_frac=0.20)
    print(f"\nCost-benefit on the top 20% (per {len(y_te)} customers):")
    print(f"  CLV per saved customer: ₦{CLV:,}   offer cost: ₦{OFFER_COST:,}   "
          f"offer success: {OFFER_SUCCESS:.0%}")
    print(f"  offers sent: {econ['n_targeted']}   true churners reached: "
          f"{econ['true_churners']}   expected saved: {econ['expected_saved']:.0f}")
    print(f"  gross value saved: ₦{econ['value_saved']:,.0f}   "
          f"offer spend: ₦{econ['offer_spend']:,.0f}")
    print(f"  NET: ₦{econ['net']:,.0f}   "
          f"(₦{econ['net_per_1000']:,.0f} per 1,000 customers)")

    bundle = {
        "pipeline": pipe, "model_name": best_name, "test_auc": float(test_auc),
        "features_raw": list(X.columns), "lift_top20": lift, "econ_top20": econ,
        "cv_board": board.reset_index().to_dict("records"),
    }
    joblib.dump(bundle, MODELS / "model.joblib")
    print(f"\nSaved model bundle -> {MODELS/'model.joblib'}")
    return {"test_auc": test_auc, "board": board, "lift": lift, "econ": econ,
            "shap": shap_note}


def _plot_importance(imp: pd.Series):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp.sort_values().plot.barh(ax=ax, color="#4C78A8")
    ax.set_title("Permutation importance (drop in ROC-AUC when shuffled)")
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(IMAGES / "permutation_importance.png", dpi=110)
    plt.close(fig)


def _cost_benefit(y_true, proba, top_frac=0.20) -> dict:
    order = np.argsort(proba)[::-1]
    n_top = int(len(proba) * top_frac)
    idx = order[:n_top]
    true_churners = int(y_true[idx].sum())
    expected_saved = true_churners * OFFER_SUCCESS
    value_saved = expected_saved * CLV
    offer_spend = n_top * OFFER_COST
    net = value_saved - offer_spend
    return {
        "n_targeted": n_top, "true_churners": true_churners,
        "expected_saved": expected_saved, "value_saved": value_saved,
        "offer_spend": offer_spend, "net": net,
        "net_per_1000": net / len(y_true) * 1000,
    }


def _shap_summary(pipe, X_tr, X_te, model_name) -> str:
    """SHAP beeswarm for tree models; skip gracefully otherwise."""
    try:
        import shap
    except Exception:
        return "shap not installed"
    if model_name not in ("RandomForest", "XGBoost"):
        return f"SHAP TreeExplainer skipped for {model_name}"
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    feat = pre.get_feature_names_out()
    Xte_t = pre.transform(X_te)
    Xte_t = Xte_t.toarray() if hasattr(Xte_t, "toarray") else np.asarray(Xte_t)
    sample = Xte_t[:500]
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(sample)
    if isinstance(sv, list):  # some versions return per-class
        sv = sv[1]
    import matplotlib.pyplot as plt
    shap.summary_plot(sv, features=sample, feature_names=feat, show=False,
                      max_display=12)
    plt.tight_layout()
    plt.savefig(IMAGES / "shap_summary.png", dpi=110, bbox_inches="tight")
    plt.close()
    return f"saved SHAP summary for {model_name}"


if __name__ == "__main__":
    main()
