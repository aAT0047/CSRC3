"""
Reproduce Main Manuscript Table 4 (Joint Multi-Label Consistency & Dynamic
Postoperative Sequential Risk Updating: Independent BR vs. Chain-SRM).

Usage:
  python run_dynamic_updating.py --data-dir ./data --output-dir ./results --n-jobs 5
"""
import os, json, time, argparse, warnings
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    accuracy_score, jaccard_score, brier_score_loss
)
from joblib import Parallel, delayed

from chain_srm import (
    LABEL_NAMES,
    ci95_summary,
    ChainSRMModel,
    DynamicUpdateChainSRM,
    AdaBoostC2Model,
    fit_predict_br,
    fit_predict_lp,
    fit_predict_cc,
)

SEED = 42
N_SPLITS = 5


def run_fold(fold_idx, tr, te, X_dum, Y):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_dum[tr]), sc.transform(X_dum[te])
    Ytr, Yte = Y[tr], Y[te]

    p_br = fit_predict_br(Xtr, Ytr, Xte)
    oof_br = np.zeros_like(Ytr, dtype=float)
    for itr, iva in KFold(n_splits=3, shuffle=True, random_state=SEED + fold_idx).split(Xtr):
        oof_br[iva] = fit_predict_br(Xtr[itr], Ytr[itr], Xtr[iva])
    br_f1_ths = []
    for q in range(5):
        best_th, best_f = 0.5, -1.0
        for th in np.linspace(0.08, 0.55, 48):
            f = f1_score(Ytr[:, q], (oof_br[:, q] >= th).astype(int), zero_division=0)
            if f > best_f:
                best_f, best_th = f, th
        br_f1_ths.append(best_th)

    p_lp = fit_predict_lp(Xtr, Ytr, Xte)
    p_cc = fit_predict_cc(Xtr, Ytr, Xte, seed=SEED + fold_idx)
    p_ac2 = AdaBoostC2Model(T=10, seed=SEED + fold_idx).fit(Xtr, Ytr).predict_proba(Xte)
    csrm = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="dp", calibrate=True, seed=SEED + fold_idx).fit(Xtr, Ytr)
    p_csrm = csrm.predict_proba(Xte)
    yh_csrm = csrm.predict(Xte)

    pos_mask = Yte.sum(axis=1) > 0
    cascade_mask = Yte.sum(axis=1) >= 2
    d1_out = {}
    for mname, yh, probs in [
        ("BR", (p_br >= 0.5).astype(int), p_br),
        ("BR (F1-tuned)", np.column_stack([(p_br[:, q] >= br_f1_ths[q]).astype(int) for q in range(5)]), p_br),
        ("LP", (p_lp >= 0.5).astype(int), p_lp),
        ("CC", (p_cc >= 0.5).astype(int), p_cc),
        ("AdaBoost.C2", (p_ac2 >= 0.5).astype(int), p_ac2),
        ("Chain-SRM", yh_csrm, p_csrm),
    ]:
        d1_out[mname] = {
            "exact_match_pos": float(accuracy_score(Yte[pos_mask], yh[pos_mask])),
            "exact_match_cascade": float(accuracy_score(Yte[cascade_mask], yh[cascade_mask])),
            "jaccard_pos": float(jaccard_score(Yte[pos_mask], yh[pos_mask], average="samples", zero_division=0)),
            "macro_f1": float(f1_score(Yte, yh, average="macro", zero_division=0)),
            "brier_mean": float(np.mean([brier_score_loss(Yte[:, q], probs[:, q]) for q in range(5)])),
        }

    dyn = DynamicUpdateChainSRM(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, seed=SEED + fold_idx).fit(Xtr, Ytr)
    d2_out = {
        "stage0_preop": {},
        "stage1_obs_SL": {},
        "stage2_obs_SL_SSI": {},
        "stage3_obs_SL_SSI_Sepsis": {},
        "stage4_obs_SL_SSI_Sepsis_ODF": {},
    }
    for q, lname in enumerate(LABEL_NAMES):
        d2_out["stage0_preop"][lname] = {
            "br_auc": float(roc_auc_score(Yte[:, q], p_br[:, q])),
            "br_ap": float(average_precision_score(Yte[:, q], p_br[:, q])),
            "br_brier": float(brier_score_loss(Yte[:, q], p_br[:, q])),
            "csrm_auc": float(roc_auc_score(Yte[:, q], p_csrm[:, q])),
            "csrm_ap": float(average_precision_score(Yte[:, q], p_csrm[:, q])),
            "csrm_brier": float(brier_score_loss(Yte[:, q], p_csrm[:, q])),
        }
    stage_keys = {
        1: "stage1_obs_SL",
        2: "stage2_obs_SL_SSI",
        3: "stage3_obs_SL_SSI_Sepsis",
        4: "stage4_obs_SL_SSI_Sepsis_ODF",
    }
    for k, skey in stage_keys.items():
        upd_probs = dyn.predict_proba_stage(Xte, Yte, obs_count=k)
        for q in range(k, 5):
            lname = LABEL_NAMES[q]
            d2_out[skey][lname] = {
                "br_auc": float(roc_auc_score(Yte[:, q], p_br[:, q])),
                "br_ap": float(average_precision_score(Yte[:, q], p_br[:, q])),
                "br_brier": float(brier_score_loss(Yte[:, q], p_br[:, q])),
                "csrm_auc": float(roc_auc_score(Yte[:, q], upd_probs[q])),
                "csrm_ap": float(average_precision_score(Yte[:, q], upd_probs[q])),
                "csrm_brier": float(brier_score_loss(Yte[:, q], upd_probs[q])),
            }
    return d1_out, d2_out


def main():
    parser = argparse.ArgumentParser(description="Run 5-fold dynamic postoperative updating experiment (Table 4).")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--labels-file", type=str, default="simulativeLabel_6.csv")
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--n-jobs", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    X_dum = pd.read_csv(os.path.join(args.data_dir, "emer_dum.csv")).iloc[:, 1:].values.astype(float)
    Y = pd.read_csv(os.path.join(args.data_dir, args.labels_file)).iloc[:, 1:].values.astype(int)
    splits = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_dum, Y))

    fold_results = Parallel(n_jobs=min(5, args.n_jobs))(
        delayed(run_fold)(fi, tr, te, X_dum, Y) for fi, (tr, te) in enumerate(splits)
    )
    d1_models = ["BR", "BR (F1-tuned)", "LP", "CC", "AdaBoost.C2", "Chain-SRM"]
    d1_metrics = ["exact_match_pos", "exact_match_cascade", "jaccard_pos", "macro_f1", "brier_mean"]
    d1_summary = {
        m: {met: ci95_summary([fold_results[fi][0][m][met] for fi in range(N_SPLITS)]) for met in d1_metrics}
        for m in d1_models
    }
    d2_summary = {}
    for skey in fold_results[0][1].keys():
        d2_summary[skey] = {
            lname: {
                met: ci95_summary([fold_results[fi][1][skey][lname][met] for fi in range(N_SPLITS)])
                for met in ["br_auc", "br_ap", "br_brier", "csrm_auc", "csrm_ap", "csrm_brier"]
            }
            for lname in fold_results[0][1][skey].keys()
        }

    json_path = os.path.join(args.output_dir, "results_summary.json")
    res = json.load(open(json_path, "r", encoding="utf-8")) if os.path.exists(json_path) else {}
    res["part_d_joint_multilabel"] = d1_summary
    res["part_d_dynamic_updating"] = d2_summary
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Updated {json_path} with Table 4 results in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
