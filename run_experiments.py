"""
Unified Experiment Runner for Chain-SRM (CSRC3).

Usage:
  python run_experiments.py --mode demo                                   # 5s quickstart verification
  python run_experiments.py --mode main        --data-dir ./data          # Tables 2, 3, and 5
  python run_experiments.py --mode dynamic     --data-dir ./data          # Table 4 (BR vs. Chain-SRM)
  python run_experiments.py --mode sensitivity --data-dir ./data          # Supplementary Tables 1–3
  python run_experiments.py --mode all         --data-dir ./data          # Full reproduction suite
"""
import os, json, time, argparse, warnings
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import chi2
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as LR
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA, QuadraticDiscriminantAnalysis as QDA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss
from joblib import Parallel, delayed

from data import (
    LABEL_NAMES,
    CLINICAL_35_SPECS,
    SINGLE_LABEL_SCORES,
    load_somip_data,
    load_demo_data,
    get_feature_matrix,
)
from models import (
    compute_dp_order,
    ChainSRMModel,
    DynamicUpdateChainSRM,
    fit_predict_single_label,
    fit_predict_br,
    fit_predict_lp,
    fit_predict_cc,
    AdaBoostC2Model,
    ECCModel,
)
from evaluation import (
    ci95_summary,
    hl_test,
    evaluate_per_label,
    evaluate_multilabel,
    evaluate_joint_positive,
)

SEED = 42
N_SPLITS = 5


def run_demo():
    """Quick 5-second end-to-end verification on synthetic cascading data."""
    print("=== Chain-SRM (CSRC3) Quickstart Demo ===")
    X, Y = load_demo_data()
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.25, random_state=SEED)
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(Xtr), sc.transform(Xte)

    p_br = fit_predict_br(Xtr, Ytr, Xte)
    csrm = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="dp", calibrate=True, seed=SEED).fit(Xtr, Ytr)
    p_cs, y_cs = csrm.predict_proba(Xte), csrm.predict(Xte)
    m_br = evaluate_per_label(Yte, p_br, (p_br >= 0.5).astype(int), LABEL_NAMES)
    m_cs = evaluate_per_label(Yte, p_cs, y_cs, LABEL_NAMES)

    print(f"DP-order optimal sequence: {[LABEL_NAMES[i] for i in csrm.order_]}, lambda={np.round(csrm.lam_, 3)}")
    for nm in LABEL_NAMES:
        print(
            f"  {nm:9s} | BR AUC={m_br[nm]['auc']:.3f} Sens={m_br[nm]['sens']:.3f} "
            f"| Chain-SRM AUC={m_cs[nm]['auc']:.3f} Sens={m_cs[nm]['sens']:.3f} "
            f"F1={m_cs[nm]['f1']:.3f} H-L={m_cs[nm]['hl_stat']:.2f}(p={m_cs[nm]['hl_p']:.2f})"
        )

    dyn = DynamicUpdateChainSRM(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, seed=SEED).fit(Xtr, Ytr)
    upd = dyn.predict_proba_stage(Xte, Yte, obs_count=2)
    print("\nDynamic Postoperative Updating (SL & SSI Observed -> Downstream Risk):")
    for q in [2, 3, 4]:
        nm = LABEL_NAMES[q]
        print(
            f"  {nm:9s} | BR Static AUC={m_br[nm]['auc']:.3f} (Brier={m_br[nm]['brier']:.4f}) "
            f"--> Chain-SRM Dynamic AUC={roc_auc_score(Yte[:, q], upd[q]):.3f} (Brier={brier_score_loss(Yte[:, q], upd[q]):.4f})"
        )
    print("\nDemo completed successfully!")


def _main_fold(fi, tr, te, X_full, Y):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_full[tr]), sc.transform(X_full[te])
    Ytr, Yte = Y[tr], Y[te]
    p_br = fit_predict_br(Xtr, Ytr, Xte)
    p_lp = fit_predict_lp(Xtr, Ytr, Xte)
    p_cc = fit_predict_cc(Xtr, Ytr, Xte, seed=SEED + fi)
    p_ac2 = AdaBoostC2Model(T=10, seed=SEED + fi).fit(Xtr, Ytr).predict_proba(Xte)
    csrm = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="dp", calibrate=True, seed=SEED + fi).fit(Xtr, Ytr)
    p_cs, y_cs = csrm.predict_proba(Xte), csrm.predict(Xte)

    fold_out = {
        "BR": evaluate_per_label(Yte, p_br, (p_br >= 0.5).astype(int), LABEL_NAMES),
        "LP": evaluate_per_label(Yte, p_lp, (p_lp >= 0.5).astype(int), LABEL_NAMES),
        "CC": evaluate_per_label(Yte, p_cc, (p_cc >= 0.5).astype(int), LABEL_NAMES),
        "AdaBoost.C2": evaluate_per_label(Yte, p_ac2, (p_ac2 >= 0.5).astype(int), LABEL_NAMES),
        "Chain-SRM": evaluate_per_label(Yte, p_cs, y_cs, LABEL_NAMES),
    }
    dp_info = {
        "fold": fi + 1,
        "order": [int(x) for x in csrm.order_],
        "order_names": [LABEL_NAMES[int(x)] for x in csrm.order_],
        "lambda": [round(float(x), 4) for x in csrm.lam_],
        "thresholds": [round(float(x), 3) for x in csrm.thresholds_],
    }
    return fold_out, dp_info


def _single_label_score(mname, Xm, splits, Y):
    per_fold = []
    for tr, te in splits:
        sc = StandardScaler()
        p = fit_predict_single_label(sc.fit_transform(Xm[tr]), Y[tr], sc.transform(Xm[te]))
        per_fold.append(evaluate_per_label(Y[te], p, (p >= 0.5).astype(int), LABEL_NAMES))
    return mname, {
        l: {k: ci95_summary([pf[l][k] for pf in per_fold]) for k in ["auc", "prec", "sens", "f1"]}
        for l in LABEL_NAMES
    }


def _hl_task(k, fi, tr, te, Xk, Y):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(Xk[tr]), sc.transform(Xk[te])
    Ytr, Yte = Y[tr], Y[te]
    p_ord = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="dp", calibrate=True, seed=SEED + fi).fit(Xtr, Ytr).predict_proba(Xte)
    m_rnd = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="random", calibrate=True, seed=100 + fi).fit(Xtr, Ytr)
    p_rnd = m_rnd.predict_proba(Xte)
    p_ac2 = AdaBoostC2Model(T=10, seed=SEED + fi).fit(Xtr, Ytr).predict_proba(Xte)
    p_ecc = ECCModel(n_chains=10, seed=SEED + fi).fit(Xtr, Ytr).predict_proba(Xte)

    out = {}
    for mk, pr in [("Chain-SRM order", p_ord), ("Chain-SRM random", p_rnd), ("AdaBoost.C2", p_ac2), ("ECC", p_ecc)]:
        out[mk] = {}
        for q, nm in enumerate(LABEL_NAMES):
            st, pv = hl_test(Yte[:, q], pr[:, q], g=10)
            out[mk][nm] = {"stat": st, "p": pv, "auc": float(roc_auc_score(Yte[:, q], pr[:, q]))}
    return k, fi, out


def run_main(data_dir, labels_file, output_dir, n_jobs):
    """Reproduce Tables 2, 3, and 5."""
    t0 = time.time()
    X_full, Y, blocks = load_somip_data(data_dir, labels_file)
    splits = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_full, Y))

    print("[Tables 3] Running multi-label baselines vs. Chain-SRM...")
    pa = Parallel(n_jobs=min(5, n_jobs))(delayed(_main_fold)(fi, tr, te, X_full, Y) for fi, (tr, te) in enumerate(splits))
    dp_orders = [x[1] for x in pa]
    table3 = {}
    for m in ["BR", "LP", "CC", "AdaBoost.C2", "Chain-SRM"]:
        table3[m] = {}
        for l in LABEL_NAMES:
            table3[m][l] = {k: ci95_summary([pa[fi][0][m][l][k] for fi in range(N_SPLITS)]) for k in ["auc", "prec", "sens", "f1"]}
            hl_mean = float(np.mean([pa[fi][0][m][l]["hl_stat"] for fi in range(N_SPLITS)]))
            table3[m][l]["hl_stat_mean"] = hl_mean
            table3[m][l]["hl_p_df8"] = float(1.0 - chi2.cdf(hl_mean, 8))

    print("[Table 2] Running 10 single-label surgical risk models...")
    pb = Parallel(n_jobs=min(10, n_jobs))(
        delayed(_single_label_score)(m, get_feature_matrix(blocks, cols), splits, Y) for m, cols in SINGLE_LABEL_SCORES.items()
    )
    table2 = {m: met for m, met in pb}
    table2["Chain-SRM"] = table3["Chain-SRM"]

    print("[Table 5] Running 35->5 feature-reduction Hosmer-Lemeshow calibration...")
    ks = [35, 30, 20, 15, 12, 10, 8, 6, 5]
    X_by_k = {k: get_feature_matrix(blocks, [s[0] for s in CLINICAL_35_SPECS[:k]]) for k in ks}
    pc = Parallel(n_jobs=n_jobs)(
        delayed(_hl_task)(k, fi, splits[fi][0], splits[fi][1], X_by_k[k], Y) for k in ks for fi in range(N_SPLITS)
    )
    table4 = {}
    for k in ks:
        table4[str(k)] = {}
        k_items = [x[2] for x in pc if x[0] == k]
        for mk in ["Chain-SRM order", "Chain-SRM random", "AdaBoost.C2", "ECC"]:
            table4[str(k)][mk] = {}
            for l in LABEL_NAMES:
                mean_st = float(np.mean([it[mk][l]["stat"] for it in k_items]))
                table4[str(k)][mk][l] = {
                    "mean_chi2": mean_st,
                    "mean_p": float(np.mean([it[mk][l]["p"] for it in k_items])),
                    "chi2_df8_p": float(1.0 - chi2.cdf(mean_st, 8)),
                    "mean_auc": float(np.mean([it[mk][l]["auc"] for it in k_items])),
                }

    out_path = os.path.join(output_dir, "results_summary.json")
    existing = json.load(open(out_path, "r", encoding="utf-8")) if os.path.exists(out_path) else {}
    existing.update({
        "metadata": {"N": int(len(Y)), "n_splits": N_SPLITS, "seed": SEED, "feat_dim_full": int(X_full.shape[1]), "feat_dim_35_ohe": int(X_by_k[35].shape[1])},
        "dp_orders": dp_orders,
        "table2": table2,
        "table3": table3,
        "table4": table4,
    })
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    print(f"Saved main results to {out_path} ({time.time() - t0:.1f}s).")


def _dynamic_fold(fi, tr, te, X_full, Y):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_full[tr]), sc.transform(X_full[te])
    Ytr, Yte = Y[tr], Y[te]

    p_br = fit_predict_br(Xtr, Ytr, Xte)
    oof_br = np.zeros_like(Ytr, dtype=float)
    for itr, iva in KFold(n_splits=3, shuffle=True, random_state=SEED + fi).split(Xtr):
        oof_br[iva] = fit_predict_br(Xtr[itr], Ytr[itr], Xtr[iva])
    br_ths = [
        max(np.linspace(0.08, 0.55, 48), key=lambda th: f1_score(Ytr[:, q], (oof_br[:, q] >= th).astype(int), zero_division=0))
        for q in range(5)
    ]

    p_lp = fit_predict_lp(Xtr, Ytr, Xte)
    p_cc = fit_predict_cc(Xtr, Ytr, Xte, seed=SEED + fi)
    p_ac2 = AdaBoostC2Model(T=10, seed=SEED + fi).fit(Xtr, Ytr).predict_proba(Xte)
    csrm = ChainSRMModel(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, order="dp", calibrate=True, seed=SEED + fi).fit(Xtr, Ytr)
    p_cs, y_cs = csrm.predict_proba(Xte), csrm.predict(Xte)

    d1 = {
        "BR": evaluate_joint_positive(Yte, p_br, (p_br >= 0.5).astype(int)),
        "BR (F1-tuned)": evaluate_joint_positive(Yte, p_br, np.column_stack([(p_br[:, q] >= br_ths[q]).astype(int) for q in range(5)])),
        "LP": evaluate_joint_positive(Yte, p_lp, (p_lp >= 0.5).astype(int)),
        "CC": evaluate_joint_positive(Yte, p_cc, (p_cc >= 0.5).astype(int)),
        "AdaBoost.C2": evaluate_joint_positive(Yte, p_ac2, (p_ac2 >= 0.5).astype(int)),
        "Chain-SRM": evaluate_joint_positive(Yte, p_cs, y_cs),
    }

    dyn = DynamicUpdateChainSRM(T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, seed=SEED + fi).fit(Xtr, Ytr)
    stage_keys = {1: "stage1_obs_SL", 2: "stage2_obs_SL_SSI", 3: "stage3_obs_SL_SSI_Sepsis", 4: "stage4_obs_SL_SSI_Sepsis_ODF"}
    d2 = {"stage0_preop": {}}
    for q, nm in enumerate(LABEL_NAMES):
        d2["stage0_preop"][nm] = {
            "br_auc": float(roc_auc_score(Yte[:, q], p_br[:, q])),
            "br_ap": float(average_precision_score(Yte[:, q], p_br[:, q])),
            "br_brier": float(brier_score_loss(Yte[:, q], p_br[:, q])),
            "csrm_auc": float(roc_auc_score(Yte[:, q], p_cs[:, q])),
            "csrm_ap": float(average_precision_score(Yte[:, q], p_cs[:, q])),
            "csrm_brier": float(brier_score_loss(Yte[:, q], p_cs[:, q])),
        }
    for k, skey in stage_keys.items():
        d2[skey] = {}
        upd = dyn.predict_proba_stage(Xte, Yte, obs_count=k)
        for q in range(k, 5):
            nm = LABEL_NAMES[q]
            d2[skey][nm] = {
                "br_auc": float(roc_auc_score(Yte[:, q], p_br[:, q])),
                "br_ap": float(average_precision_score(Yte[:, q], p_br[:, q])),
                "br_brier": float(brier_score_loss(Yte[:, q], p_br[:, q])),
                "csrm_auc": float(roc_auc_score(Yte[:, q], upd[q])),
                "csrm_ap": float(average_precision_score(Yte[:, q], upd[q])),
                "csrm_brier": float(brier_score_loss(Yte[:, q], upd[q])),
            }
    return d1, d2


def run_dynamic(data_dir, labels_file, output_dir, n_jobs):
    """Reproduce Table 4 (Joint Multi-Label Consistency & Dynamic Postoperative Updating)."""
    t0 = time.time()
    X_full, Y, _ = load_somip_data(data_dir, labels_file)
    splits = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_full, Y))
    print("[Table 4] Running dynamic postoperative risk updating (BR vs. Chain-SRM)...")
    fr = Parallel(n_jobs=min(5, n_jobs))(delayed(_dynamic_fold)(fi, tr, te, X_full, Y) for fi, (tr, te) in enumerate(splits))

    d1_sum = {
        m: {met: ci95_summary([fr[fi][0][m][met] for fi in range(N_SPLITS)]) for met in fr[0][0][m]}
        for m in fr[0][0]
    }
    d2_sum = {
        sk: {
            l: {met: ci95_summary([fr[fi][1][sk][l][met] for fi in range(N_SPLITS)]) for met in fr[0][1][sk][l]}
            for l in fr[0][1][sk]
        }
        for sk in fr[0][1]
    }
    out_path = os.path.join(output_dir, "results_summary.json")
    existing = json.load(open(out_path, "r", encoding="utf-8")) if os.path.exists(out_path) else {}
    existing["part_d_joint_multilabel"] = d1_sum
    existing["part_d_dynamic_updating"] = d2_sum
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    print(f"Saved Table 4 results to {out_path} ({time.time() - t0:.1f}s).")


def _learner_factory(name):
    def factory(s):
        if name == "Logistic Regression":
            return LR(C=0.5, solver="lbfgs", max_iter=150), True
        if name == "Linear SVM":
            return LinearSVC(C=0.1, dual=False, tol=5e-2, max_iter=150, random_state=s), True
        if name == "GaussianNB":
            return GaussianNB(var_smoothing=1e-6), True
        if name == "LDA":
            return LDA(solver="lsqr", shrinkage="auto"), False
        if name == "QDA":
            return QDA(reg_param=0.5), False
        if name == "Decision Tree":
            return DecisionTreeClassifier(max_depth=6, min_samples_leaf=25, random_state=s), True
        if name == "Random Forest":
            return RandomForestClassifier(n_estimators=25, max_depth=8, min_samples_leaf=20, random_state=s, n_jobs=1), True
        if name == "Extra Trees":
            return ExtraTreesClassifier(n_estimators=25, max_depth=10, min_samples_leaf=20, random_state=s, n_jobs=1), True
        if name == "Gradient Boosting":
            return HistGradientBoostingClassifier(max_iter=30, max_depth=4, learning_rate=0.1, min_samples_leaf=30, random_state=s), True
        raise ValueError(name)
    return factory


def _sens_learner_fold(lm, fi, tr, te, X_full, Y, order, lam):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_full[tr]), sc.transform(X_full[te])
    Ytr, Yte = Y[tr], Y[te]
    T_use = 10 if lm in ("Logistic Regression", "GaussianNB", "LDA", "QDA") else 5
    m = ChainSRMModel(T=T_use, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, calibrate=True, base_learner_fn=_learner_factory(lm), cal_cv=0, seed=SEED + fi)
    m.fit(Xtr, Ytr, precomputed_order=order, precomputed_lam=lam)
    p, yh = m.predict_proba(Xte), m.predict(Xte)
    return lm, fi, evaluate_per_label(Yte, p, yh, LABEL_NAMES), evaluate_multilabel(Yte, yh)


def _sens_hp_fold(Tv, b1, b2, b3, fi, tr, te, X_full, Y, order, lam):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_full[tr]), sc.transform(X_full[te])
    Ytr, Yte = Y[tr], Y[te]
    m = ChainSRMModel(T=Tv, beta_ok=b1, beta_fn=b2, beta_fp=b3, calibrate=True, cal_cv=0, seed=SEED + fi)
    m.fit(Xtr, Ytr, precomputed_order=order, precomputed_lam=lam)
    p, yh = m.predict_proba(Xte), m.predict(Xte)
    ml = evaluate_multilabel(Yte, yh)
    ml["mean_auc"] = float(np.mean([roc_auc_score(Yte[:, q], p[:, q]) for q in range(5)]))
    return (Tv, b1, b2, b3), fi, ml


def run_sensitivity(data_dir, labels_file, output_dir, n_jobs):
    """Reproduce Supplementary Tables 1–3."""
    t0 = time.time()
    X_full, Y, _ = load_somip_data(data_dir, labels_file)
    splits = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_full, Y))
    main_json = os.path.join(output_dir, "results_summary.json")
    if os.path.exists(main_json) and "dp_orders" in json.load(open(main_json, "r", encoding="utf-8")):
        dp = json.load(open(main_json, "r", encoding="utf-8"))["dp_orders"]
        orders, lams = [d["order"] for d in dp], [d["lambda"] for d in dp]
    else:
        orders, lams = [], []
        for fi, (tr, _) in enumerate(splits):
            o, l, _ = compute_dp_order(StandardScaler().fit_transform(X_full[tr]), Y[tr], seed=SEED + fi)
            orders.append(o)
            lams.append(l)

    learners = ["Logistic Regression", "Linear SVM", "GaussianNB", "LDA", "QDA", "Decision Tree", "Random Forest", "Extra Trees", "Gradient Boosting"]
    print("[Supp Tables 1–2] Running 9 base learners...")
    lr_res = []
    for lm in learners:
        lr_res.extend(Parallel(n_jobs=min(5, n_jobs))(delayed(_sens_learner_fold)(lm, fi, splits[fi][0], splits[fi][1], X_full, Y, orders[fi], lams[fi]) for fi in range(N_SPLITS)))
    st1 = {lm: {l: {k: ci95_summary([x[2][l][k] for x in lr_res if x[0] == lm]) for k in ["auc", "prec", "sens", "f1"]} for l in LABEL_NAMES} for lm in learners}
    st2 = {lm: {k: float(np.mean([x[3][k] for x in lr_res if x[0] == lm])) for k in lr_res[0][3]} for lm in learners}

    print("[Supp Table 3] Running 36 hyperparameter configs (T x B1 x B2)...")
    grid = [(Tv, b1, b2, 1.0) for Tv in [2, 5, 10, 20] for b1 in [0.3, 0.5, 0.7] for b2 in [1.0, 1.5, 2.0]]
    hp_res = Parallel(n_jobs=n_jobs)(delayed(_sens_hp_fold)(Tv, b1, b2, b3, fi, splits[fi][0], splits[fi][1], X_full, Y, orders[fi], lams[fi]) for (Tv, b1, b2, b3) in grid for fi in range(N_SPLITS))
    st3 = []
    for key in grid:
        items = [x[2] for x in hp_res if x[0] == key]
        row = {"T": key[0], "B1": key[1], "B2": key[2], "B3": key[3]}
        for k in items[0]:
            row[k] = float(np.mean([it[k] for it in items]))
        st3.append(row)

    out_path = os.path.join(output_dir, "supp_part3_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"supp_table1": st1, "supp_table2": st2, "supp_table3": st3}, f, indent=2)
    print(f"Saved Supplementary Tables 1–3 to {out_path} ({time.time() - t0:.1f}s).")


def main():
    parser = argparse.ArgumentParser(description="Chain-SRM (CSRC3) Unified Experiment Runner")
    parser.add_argument("--mode", choices=["demo", "main", "dynamic", "sensitivity", "all"], default="demo")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--labels-file", type=str, default="simulativeLabel_6.csv")
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.mode == "demo":
        run_demo()
    elif args.mode == "main":
        run_main(args.data_dir, args.labels_file, args.output_dir, args.n_jobs)
    elif args.mode == "dynamic":
        run_dynamic(args.data_dir, args.labels_file, args.output_dir, args.n_jobs)
    elif args.mode == "sensitivity":
        run_sensitivity(args.data_dir, args.labels_file, args.output_dir, args.n_jobs)
    elif args.mode == "all":
        run_main(args.data_dir, args.labels_file, args.output_dir, args.n_jobs)
        run_dynamic(args.data_dir, args.labels_file, args.output_dir, args.n_jobs)
        run_sensitivity(args.data_dir, args.labels_file, args.output_dir, args.n_jobs)


if __name__ == "__main__":
    main()
