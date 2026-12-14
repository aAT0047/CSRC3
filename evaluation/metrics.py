"""
Evaluation Metrics:
  - Per-label discrimination & classification (AUC, PR-AUC, Precision, Sensitivity, F1, Brier)
  - Multi-label aggregate metrics (Hamming Loss, Subset Accuracy, Micro/Macro P/R/F1)
  - High-risk positive-cohort exact-match & Jaccard consistency
  - Hosmer-Lemeshow goodness-of-fit calibration test (Supplementary Eqs. S1–S2)
  - 95% t-based confidence interval aggregation across cross-validation folds
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, t as student_t
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    hamming_loss,
    accuracy_score,
    jaccard_score,
)


def ci95_summary(vals):
    """Compute fold mean and 95% t-based confidence interval clamped to [0, 1]."""
    arr = np.asarray(vals, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return {"mean": mean, "lo": mean, "hi": mean}
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    tcrit = float(student_t.ppf(0.975, df=len(arr) - 1))
    return {"mean": mean, "lo": max(0.0, mean - tcrit * se), "hi": min(1.0, mean + tcrit * se)}


def hl_test(y_true, y_prob, g=10):
    """Hosmer-Lemeshow chi-square calibration test across g risk deciles (df = g - 2 = 8)."""
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=int), "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=g)
    grp = df.groupby("bin", observed=False)
    obs_1 = grp["y"].sum()
    n_g = grp["y"].count()
    obs_0 = n_g - obs_1
    exp_1 = grp["p"].sum()
    exp_0 = n_g - exp_1
    valid = (exp_1 > 1e-9) & (exp_0 > 1e-9)
    stat = float(
        (
            ((obs_1[valid] - exp_1[valid]) ** 2) / exp_1[valid]
            + ((obs_0[valid] - exp_0[valid]) ** 2) / exp_0[valid]
        ).sum()
    )
    df_hl = max(int(valid.sum()) - 2, 1)
    return stat, float(1.0 - chi2.cdf(stat, df_hl))


def evaluate_per_label(y_true, y_prob, y_pred, label_names):
    """Evaluate AUC, PR-AUC, Precision, Sensitivity, F1, Brier, and H-L for each complication."""
    out = {}
    for q, lname in enumerate(label_names):
        st, pv = hl_test(y_true[:, q], y_prob[:, q])
        out[lname] = {
            "auc": float(roc_auc_score(y_true[:, q], y_prob[:, q])),
            "ap": float(average_precision_score(y_true[:, q], y_prob[:, q])),
            "prec": float(precision_score(y_true[:, q], y_pred[:, q], zero_division=0)),
            "sens": float(recall_score(y_true[:, q], y_pred[:, q], zero_division=0)),
            "f1": float(f1_score(y_true[:, q], y_pred[:, q], zero_division=0)),
            "brier": float(brier_score_loss(y_true[:, q], y_prob[:, q])),
            "hl_stat": st,
            "hl_p": pv,
        }
    return out


def evaluate_multilabel(y_true, y_pred):
    """Evaluate aggregate Hamming Loss, Subset Accuracy, and Micro/Macro P/R/F1."""
    return {
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "subset_acc": float(accuracy_score(y_true, y_pred)),
        "micro_prec": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_rec": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_prec": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_rec": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def evaluate_joint_positive(y_true, y_prob, y_pred):
    """Evaluate joint multi-complication consistency on complication-positive & cascade (>=2) cohorts."""
    pos_mask = y_true.sum(axis=1) > 0
    cascade_mask = y_true.sum(axis=1) >= 2
    return {
        "exact_match_pos": float(accuracy_score(y_true[pos_mask], y_pred[pos_mask])),
        "exact_match_cascade": float(accuracy_score(y_true[cascade_mask], y_pred[cascade_mask])),
        "jaccard_pos": float(jaccard_score(y_true[pos_mask], y_pred[pos_mask], average="samples", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "brier_mean": float(np.mean([brier_score_loss(y_true[:, q], y_prob[:, q]) for q in range(y_true.shape[1])])),
    }
