"""
Self-contained quickstart demo for Chain-SRM (CSRC3).
Runs in ~5 seconds on synthetic cascading multi-label surgical risk data
(no restricted clinical dataset required) to verify installation, DP-order,
Chain-SRM training/calibration, dynamic postoperative updating, and H-L testing.
"""
import os, warnings
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, recall_score, brier_score_loss
from chain_srm import (
    LABEL_NAMES,
    ChainSRMModel,
    DynamicUpdateChainSRM,
    fit_predict_br,
    hl_test,
)


def make_synthetic_cascade(n=2500, d=20, seed=42):
    """Generate imbalanced (~9% prevalence) synthetic multi-complication cascade data."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    w = rng.randn(d) * 0.55
    base_logit = X @ w - 2.6
    Y = np.zeros((n, 5), dtype=int)
    p0 = 1.0 / (1.0 + np.exp(-base_logit))
    Y[:, 0] = (rng.rand(n) < p0).astype(int)
    for q in range(1, 5):
        l_q = base_logit + 2.8 * Y[:, q - 1] + 0.35 * (X @ rng.randn(d) * 0.3) - 0.3
        pq = 1.0 / (1.0 + np.exp(-l_q))
        Y[:, q] = (rng.rand(n) < pq).astype(int)
    return X, Y


def main():
    print("=== Chain-SRM (CSRC3) Quickstart Demo ===")
    X, Y = make_synthetic_cascade()
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.25, random_state=42)
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(Xtr), sc.transform(Xte)
    print(f"Synthetic cohort: N={len(X)} (train={len(Xtr)}, test={len(Xte)}), prevalences={np.round(Y.mean(axis=0), 3)}")

    # 1. Preoperative BR vs Chain-SRM
    p_br = fit_predict_br(Xtr, Ytr, Xte)
    model = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="dp", calibrate=True, seed=42).fit(Xtr, Ytr)
    p_cs = model.predict_proba(Xte)
    y_cs = model.predict(Xte)
    print(f"DP-order optimal sequence: {[LABEL_NAMES[i] for i in model.order_]}, lambda={np.round(model.lam_, 3)}")
    print("\n--- Preoperative Comparison (BR vs. Chain-SRM) ---")
    for q, nm in enumerate(LABEL_NAMES):
        hl_stat, hl_p = hl_test(Yte[:, q], p_cs[:, q])
        print(
            f"  {nm:9s} | BR AUC={roc_auc_score(Yte[:, q], p_br[:, q]):.3f} Sens={recall_score(Yte[:, q], (p_br[:, q] >= 0.5).astype(int)):.3f} "
            f"| Chain-SRM AUC={roc_auc_score(Yte[:, q], p_cs[:, q]):.3f} Sens={recall_score(Yte[:, q], y_cs[:, q]):.3f} "
            f"F1={f1_score(Yte[:, q], y_cs[:, q]):.3f} H-L={hl_stat:.2f}(p={hl_p:.2f})"
        )

    # 2. Dynamic Postoperative Risk Updating (Stage t1: SL observed -> predict SSI..Mortality)
    dyn = DynamicUpdateChainSRM(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, seed=42).fit(Xtr, Ytr)
    upd = dyn.predict_proba_stage(Xte, Yte, obs_count=2)  # SL & SSI observed
    print("\n--- Dynamic Postoperative Updating (SL & SSI Observed -> Downstream Risk) ---")
    for q in [2, 3, 4]:
        nm = LABEL_NAMES[q]
        print(
            f"  {nm:9s} | BR Static AUC={roc_auc_score(Yte[:, q], p_br[:, q]):.3f} (Brier={brier_score_loss(Yte[:, q], p_br[:, q]):.4f}) "
            f"--> Chain-SRM Dynamic AUC={roc_auc_score(Yte[:, q], upd[q]):.3f} (Brier={brier_score_loss(Yte[:, q], upd[q]):.4f})"
        )
    print("\nDemo completed successfully!")


if __name__ == "__main__":
    main()
