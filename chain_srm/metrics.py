"""Statistical summaries and Hosmer-Lemeshow goodness-of-fit utilities (Eqs. S1–S2)."""
import numpy as np
import pandas as pd
from scipy.stats import chi2, t as student_t


def ci95_summary(vals):
    """Return 5-fold mean and t-based 95% confidence interval clamped to [0, 1]."""
    arr = np.asarray(vals, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return {"mean": mean, "lo": mean, "hi": mean}
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    tcrit = float(student_t.ppf(0.975, df=len(arr) - 1))
    return {"mean": mean, "lo": max(0.0, mean - tcrit * se), "hi": min(1.0, mean + tcrit * se)}


def hl_test(y_true, y_prob, g=10):
    """
    Hosmer-Lemeshow goodness-of-fit calibration test (Supplementary Eqs. S1–S2).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Binary ground-truth labels in {0, 1}.
    y_prob : array-like of shape (n_samples,)
        Predicted event probabilities in (0, 1).
    g : int, default=10
        Number of risk decile groups (df = g - 2 = 8).

    Returns
    -------
    stat : float
        Hosmer-Lemeshow chi-square statistic T_HL.
    pval : float
        Upper-tail chi-square P-value (P >= 0.05 indicates acceptable fit).
    """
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
    pval = float(1.0 - chi2.cdf(stat, df_hl))
    return stat, pval
