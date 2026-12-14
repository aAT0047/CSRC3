"""
Reproduce Main Manuscript Tables 2, 3, and 5 via leak-free 5-fold cross-validation:
  - Table 2: 10 published single-label clinical risk models vs. Chain-SRM.
  - Table 3: Multi-label baselines (BR, LP, CC, AdaBoost.C2) vs. Chain-SRM.
  - Table 5: Hosmer-Lemeshow calibration across 35 -> 5 clinical features.

Usage:
  python run_main_benchmarks.py --data-dir ./data --output-dir ./results --n-jobs 14
"""
import os, json, time, argparse, warnings
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from joblib import Parallel, delayed

from chain_srm import (
    LABEL_NAMES,
    CLINICAL_35_SPECS,
    SINGLE_LABEL_SCORES,
    build_clinical_feature_blocks,
    ci95_summary,
    hl_test,
    ChainSRMModel,
    AdaBoostC2Model,
    ECCModel,
    fit_predict_br,
    fit_predict_lp,
    fit_predict_cc,
)

SEED = 42
N_SPLITS = 5


def run_part_a_fold(fold_idx, tr, te, X_dum, Y):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_dum[tr]), sc.transform(X_dum[te])
    Ytr, Yte = Y[tr], Y[te]

    p_br = fit_predict_br(Xtr, Ytr, Xte)
    p_lp = fit_predict_lp(Xtr, Ytr, Xte)
    p_cc = fit_predict_cc(Xtr, Ytr, Xte, seed=SEED + fold_idx)
    p_ac2 = AdaBoostC2Model(T=10, seed=SEED + fold_idx).fit(Xtr, Ytr).predict_proba(Xte)
    csrm = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="dp", calibrate=True, seed=SEED + fold_idx).fit(Xtr, Ytr)
    p_csrm = csrm.predict_proba(Xte)
    yh_csrm = csrm.predict(Xte)

    fold_out = {}
    for mname, probs, preds in [
        ("BR", p_br, (p_br >= 0.5).astype(int)),
        ("LP", p_lp, (p_lp >= 0.5).astype(int)),
        ("CC", p_cc, (p_cc >= 0.5).astype(int)),
        ("AdaBoost.C2", p_ac2, (p_ac2 >= 0.5).astype(int)),
        ("Chain-SRM", p_csrm, yh_csrm),
    ]:
        fold_out[mname] = {}
        for q, lname in enumerate(LABEL_NAMES):
            st, pv = hl_test(Yte[:, q], probs[:, q])
            fold_out[mname][lname] = {
                "auc": float(roc_auc_score(Yte[:, q], probs[:, q])),
                "prec": float(precision_score(Yte[:, q], preds[:, q], zero_division=0)),
                "sens": float(recall_score(Yte[:, q], preds[:, q], zero_division=0)),
                "f1": float(f1_score(Yte[:, q], preds[:, q], zero_division=0)),
                "hl_stat": st,
                "hl_p": pv,
            }
    dp_info = {
        "fold": fold_idx + 1,
        "order": [int(x) for x in csrm.order_],
        "order_names": [LABEL_NAMES[int(x)] for x in csrm.order_],
        "lambda": [round(float(x), 4) for x in csrm.lam_],
        "thresholds": [round(float(x), 3) for x in csrm.thresholds_],
    }
    return fold_out, dp_info


def run_part_b_model(mname, Xm, splits, Y):
    fold_res = {l: {"auc": [], "prec": [], "sens": [], "f1": []} for l in LABEL_NAMES}
    for tr, te in splits:
        sc = StandardScaler()
        Xtr, Xte = sc.fit_transform(Xm[tr]), sc.transform(Xm[te])
        for q, lname in enumerate(LABEL_NAMES):
            clf = LR(C=1.0, solver="lbfgs", max_iter=200).fit(Xtr, Y[tr, q])
            p = clf.predict_proba(Xte)[:, 1]
            yh = (p >= 0.5).astype(int)
            fold_res[lname]["auc"].append(roc_auc_score(Y[te, q], p))
            fold_res[lname]["prec"].append(precision_score(Y[te, q], yh, zero_division=0))
            fold_res[lname]["sens"].append(recall_score(Y[te, q], yh, zero_division=0))
            fold_res[lname]["f1"].append(f1_score(Y[te, q], yh, zero_division=0))
    return mname, {
        lname: {k: ci95_summary(fold_res[lname][k]) for k in ["auc", "prec", "sens", "f1"]}
        for lname in LABEL_NAMES
    }


def run_part_c_task(k, fold_idx, tr, te, Xk, Y):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(Xk[tr]), sc.transform(Xk[te])
    Ytr, Yte = Y[tr], Y[te]

    m_ord = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="dp", calibrate=True, seed=SEED + fold_idx).fit(Xtr, Ytr)
    p_ord = m_ord.predict_proba(Xte)
    m_rnd = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="random", calibrate=True, seed=100 + fold_idx).fit(Xtr, Ytr)
    p_rnd = m_rnd.predict_proba(Xte)
    p_rnd_raw = m_rnd._raw_predict(m_rnd.learners_, m_rnd.W_, m_rnd.order_, Xte)
    p_ac2 = AdaBoostC2Model(T=10, seed=SEED + fold_idx).fit(Xtr, Ytr).predict_proba(Xte)
    p_ecc = ECCModel(n_chains=10, seed=SEED + fold_idx).fit(Xtr, Ytr).predict_proba(Xte)

    out = {}
    for mk, pr in [
        ("Chain-SRM order", p_ord),
        ("Chain-SRM random", p_rnd),
        ("Chain-SRM random (raw)", p_rnd_raw),
        ("AdaBoost.C2", p_ac2),
        ("ECC", p_ecc),
    ]:
        out[mk] = {}
        for q, lname in enumerate(LABEL_NAMES):
            st, pv = hl_test(Yte[:, q], pr[:, q], g=10)
            out[mk][lname] = {"stat": st, "p": pv, "auc": float(roc_auc_score(Yte[:, q], pr[:, q]))}
    return k, fold_idx, out


def main():
    parser = argparse.ArgumentParser(description="Run main 5-fold CV benchmarks (Tables 2, 3, and 5).")
    parser.add_argument("--data-dir", type=str, default="./data", help="Directory containing SOMIP CSV files.")
    parser.add_argument("--labels-file", type=str, default="simulativeLabel_6.csv", help="5-outcome binary label CSV filename.")
    parser.add_argument("--output-dir", type=str, default="./results", help="Output directory for JSON results.")
    parser.add_argument("--n-jobs", type=int, default=8, help="Parallel worker count.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t_start = time.time()
    esurv = pd.read_csv(os.path.join(args.data_dir, "emer_0912_with_survival.csv"))
    edum = pd.read_csv(os.path.join(args.data_dir, "emer_dum.csv")).iloc[:, 1:]
    Y = pd.read_csv(os.path.join(args.data_dir, args.labels_file)).iloc[:, 1:].values.astype(int)
    X_dum = edum.values.astype(float)
    feature_blocks = build_clinical_feature_blocks(esurv)

    def get_mat(names):
        return pd.concat([feature_blocks[n] for n in names], axis=1).values.astype(float)

    splits = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_dum, Y))

    print("[PART A] Multi-label benchmarks (Table 3)...")
    part_a_res = Parallel(n_jobs=min(5, args.n_jobs))(
        delayed(run_part_a_fold)(fi, tr, te, X_dum, Y) for fi, (tr, te) in enumerate(splits)
    )
    table3 = {}
    dp_orders_log = [x[1] for x in part_a_res]
    for mname in ["BR", "LP", "CC", "AdaBoost.C2", "Chain-SRM"]:
        table3[mname] = {}
        for lname in LABEL_NAMES:
            table3[mname][lname] = {
                k: ci95_summary([part_a_res[fi][0][mname][lname][k] for fi in range(N_SPLITS)])
                for k in ["auc", "prec", "sens", "f1"]
            }
            table3[mname][lname]["hl_stat_mean"] = float(np.mean([part_a_res[fi][0][mname][lname]["hl_stat"] for fi in range(N_SPLITS)]))
            table3[mname][lname]["hl_p_df8"] = float(1.0 - chi2.cdf(table3[mname][lname]["hl_stat_mean"], 8))

    print("[PART B] Single-label clinical risk scores (Table 2)...")
    part_b_res = Parallel(n_jobs=min(10, args.n_jobs))(
        delayed(run_part_b_model)(mname, get_mat(cols), splits, Y) for mname, cols in SINGLE_LABEL_SCORES.items()
    )
    table2 = {mname: metrics for mname, metrics in part_b_res}
    table2["Chain-SRM"] = table3["Chain-SRM"]

    FEAT_COUNTS = [35, 30, 20, 15, 12, 10, 8, 6, 5]
    print("[PART C] Feature-reduction Hosmer-Lemeshow calibration (Table 5)...")
    X_by_k = {k: get_mat([s[0] for s in CLINICAL_35_SPECS[:k]]) for k in FEAT_COUNTS}
    tasks = [(k, fi, splits[fi][0], splits[fi][1]) for k in FEAT_COUNTS for fi in range(N_SPLITS)]
    part_c_res = Parallel(n_jobs=args.n_jobs)(
        delayed(run_part_c_task)(k, fi, tr, te, X_by_k[k], Y) for k, fi, tr, te in tasks
    )
    table4 = {}
    for k in FEAT_COUNTS:
        table4[str(k)] = {}
        k_items = [x[2] for x in part_c_res if x[0] == k]
        for mk in ["Chain-SRM order", "Chain-SRM random", "Chain-SRM random (raw)", "AdaBoost.C2", "ECC"]:
            table4[str(k)][mk] = {}
            for lname in LABEL_NAMES:
                stats = [item[mk][lname]["stat"] for item in k_items]
                pvals = [item[mk][lname]["p"] for item in k_items]
                aucs = [item[mk][lname]["auc"] for item in k_items]
                mean_st = float(np.mean(stats))
                table4[str(k)][mk][lname] = {
                    "mean_chi2": mean_st,
                    "mean_p": float(np.mean(pvals)),
                    "chi2_df8_p": float(1.0 - chi2.cdf(mean_st, 8)),
                    "mean_auc": float(np.mean(aucs)),
                }

    out_path = os.path.join(args.output_dir, "results_summary.json")
    results = {
        "metadata": {
            "N": int(len(Y)),
            "n_splits": N_SPLITS,
            "seed": SEED,
            "prevalences": {LABEL_NAMES[i]: float(Y[:, i].mean()) for i in range(5)},
            "feat_dim_full": int(X_dum.shape[1]),
            "feat_dim_35_ohe": int(X_by_k[35].shape[1]),
        },
        "dp_orders": dp_orders_log,
        "table2": table2,
        "table3": table3,
        "table4": table4,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path} in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
