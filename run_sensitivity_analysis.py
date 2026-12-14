"""
Reproduce Supplementary Tables 1, 2, and 3 (Base Learner & Hyperparameter
Sensitivity Analysis under leak-free 5-fold cross-validation).

Usage:
  python run_sensitivity_analysis.py --data-dir ./data --output-dir ./results --n-jobs 14
"""
import os, json, time, argparse, warnings
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as LR
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA, QuadraticDiscriminantAnalysis as QDA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, hamming_loss, accuracy_score
from joblib import Parallel, delayed

from chain_srm import LABEL_NAMES, ci95_summary, compute_dp_order, ChainSRMModel

SEED = 42
N_SPLITS = 5


def make_base_learner(name, seed=42):
    if name == "Logistic Regression":
        return LR(C=0.5, solver="lbfgs", max_iter=150), True
    if name == "Linear SVM":
        return LinearSVC(C=0.1, dual=False, tol=5e-2, max_iter=150, random_state=seed), True
    if name == "GaussianNB":
        return GaussianNB(var_smoothing=1e-6), True
    if name == "LDA":
        return LDA(solver="lsqr", shrinkage="auto"), False
    if name == "QDA":
        return QDA(reg_param=0.5), False
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=25, random_state=seed), True
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=25, max_depth=8, min_samples_leaf=20, random_state=seed, n_jobs=1), True
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=25, max_depth=10, min_samples_leaf=20, random_state=seed, n_jobs=1), True
    if name == "Gradient Boosting":
        return HistGradientBoostingClassifier(max_iter=30, max_depth=4, learning_rate=0.1, min_samples_leaf=30, random_state=seed), True
    raise ValueError(name)


def get_prob(clf, X):
    p = clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else expit(clf.decision_function(X))
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def fit_predict_chain_learner(lname_model, Xtr, Ytr, Xte, order, lam, seed=42):
    Q = Ytr.shape[1]
    T_use = 10 if lname_model in ("Logistic Regression", "GaussianNB", "LDA", "QDA") else 5

    def fit_boost(X, Y):
        m_n = len(X)
        Dst = np.ones((Q, m_n)) / m_n
        learners, alphas, stopped = [], np.zeros((T_use, Q)), np.zeros(Q, dtype=bool)
        for t in range(T_use):
            Xc = np.array(X, dtype=float)
            rl = [None] * Q
            for qq in order:
                if stopped[qq]:
                    p_tr = get_prob(learners[-1][qq], Xc)
                    rl[qq] = learners[-1][qq]
                    Xc = np.hstack([Xc, p_tr.reshape(-1, 1)])
                    continue
                clf, supports_sw = make_base_learner(lname_model, seed=seed + t * 7 + qq)
                if supports_sw:
                    clf.fit(Xc, Y[:, qq], sample_weight=Dst[qq] * m_n)
                else:
                    idx = np.random.RandomState(seed + t * 13 + qq).choice(m_n, size=m_n, replace=True, p=Dst[qq])
                    clf.fit(Xc[idx], Y[idx, qq])
                rl[qq] = clf
                p_tr = get_prob(clf, Xc)
                pred_tr = (p_tr >= 0.5).astype(int)
                err = float(np.sum(Dst[qq] * (pred_tr != Y[:, qq])))
                if err < 0.01:
                    alphas[t, qq] = 1.0
                    stopped[qq] = True
                elif err >= 0.5:
                    alphas[t, qq] = 0.0
                else:
                    yh = np.where(pred_tr == Y[:, qq], 1.0, -1.0)
                    beta = np.where(pred_tr == Y[:, qq], 0.7, np.where((Y[:, qq] == 1) & (pred_tr == 0), 2.0, 1.0))
                    r_t = np.clip(float(np.sum(Dst[qq] * beta * yh)), 1e-4, 1.0 - 1e-4)
                    alpha = 0.5 * np.log((1.0 + r_t) / (1.0 - r_t))
                    alphas[t, qq] = alpha
                    Dn = np.clip(Dst[qq] * beta * np.exp(-lam[qq] * alpha * yh), 1e-12, None)
                    Dst[qq] = Dn / np.sum(Dn)
                Xc = np.hstack([Xc, p_tr.reshape(-1, 1)])
            learners.append(rl)
        W = np.zeros_like(alphas)
        for q in range(Q):
            s = np.sum(np.abs(alphas[:, q]))
            W[:, q] = alphas[:, q] / s if s > 0 else np.eye(T_use)[0]
        return learners, W

    def raw_scores(learners, W, Xt):
        sc = np.zeros((len(Xt), Q))
        for t in range(T_use):
            Xc = np.array(Xt, dtype=float)
            for qq in order:
                p_a = get_prob(learners[t][qq], Xc)
                sc[:, qq] += W[t, qq] * logit(p_a)
                Xc = np.hstack([Xc, p_a.reshape(-1, 1)])
        return sc

    itr, iva = train_test_split(np.arange(len(Xtr)), test_size=0.25, random_state=seed)
    li, wi = fit_boost(Xtr[itr], Ytr[itr])
    va_sc = raw_scores(li, wi, Xtr[iva])
    learners, W = fit_boost(Xtr, Ytr)
    te_sc = raw_scores(learners, W, Xte)
    probs, preds = np.zeros_like(te_sc), np.zeros_like(te_sc, dtype=int)
    for q in range(Q):
        cal = LR(C=10.0, solver="lbfgs").fit(va_sc[:, [q]], Ytr[iva, q])
        p_va = cal.predict_proba(va_sc[:, [q]])[:, 1]
        best_th, best_f = 0.5, -1.0
        for th in np.linspace(0.08, 0.55, 48):
            f = f1_score(Ytr[iva, q], (p_va >= th).astype(int), zero_division=0)
            if f > best_f:
                best_f, best_th = f, th
        probs[:, q] = np.clip(cal.predict_proba(te_sc[:, [q]])[:, 1], 1e-6, 1.0 - 1e-6)
        preds[:, q] = (probs[:, q] >= best_th).astype(int)
    return probs, preds


def run_learner_task(lm, fi, tr, te, X_dum, Y, dp_order, dp_lam):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_dum[tr]), sc.transform(X_dum[te])
    Ytr, Yte = Y[tr], Y[te]
    probs, preds = fit_predict_chain_learner(lm, Xtr, Ytr, Xte, dp_order, dp_lam, seed=SEED + fi)
    per_label = {
        nm: {
            "auc": float(roc_auc_score(Yte[:, q], probs[:, q])),
            "prec": float(precision_score(Yte[:, q], preds[:, q], zero_division=0)),
            "sens": float(recall_score(Yte[:, q], preds[:, q], zero_division=0)),
            "f1": float(f1_score(Yte[:, q], preds[:, q], zero_division=0)),
        }
        for q, nm in enumerate(LABEL_NAMES)
    }
    ml = {
        "hamming_loss": float(hamming_loss(Yte, preds)),
        "subset_acc": float(accuracy_score(Yte, preds)),
        "micro_prec": float(precision_score(Yte, preds, average="micro", zero_division=0)),
        "micro_rec": float(recall_score(Yte, preds, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(Yte, preds, average="micro", zero_division=0)),
        "macro_prec": float(precision_score(Yte, preds, average="macro", zero_division=0)),
        "macro_rec": float(recall_score(Yte, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(Yte, preds, average="macro", zero_division=0)),
    }
    return lm, fi, per_label, ml


def run_hyperparam_task(Tv, b1, b2, b3, fi, tr, te, X_dum, Y, dp_order, dp_lam):
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(X_dum[tr]), sc.transform(X_dum[te])
    Ytr, Yte = Y[tr], Y[te]
    m = ChainSRMModel(T=Tv, beta_ok=b1, beta_fn=b2, beta_fp=b3, order=dp_order, calibrate=True, seed=SEED + fi)
    m.Q, m.order_, m.lam_ = Ytr.shape[1], list(dp_order), np.array(dp_lam, dtype=float)
    m.learners_, m.W_ = m._fit_boosting(Xtr, Ytr, m.order_, m.lam_)
    itr, iva = train_test_split(np.arange(len(Xtr)), test_size=0.25, random_state=SEED + fi)
    li, wi = m._fit_boosting(Xtr[itr], Ytr[itr], m.order_, m.lam_)
    va_sc = m._raw_scores(li, wi, m.order_, Xtr[iva])
    m.calibrators_, m.thresholds_ = [], []
    for q in range(m.Q):
        cal = LR(C=10.0, solver="lbfgs").fit(va_sc[:, [q]], Ytr[iva, q])
        m.calibrators_.append(cal)
        p_cal = cal.predict_proba(va_sc[:, [q]])[:, 1]
        best_th, best_f1 = 0.5, -1.0
        for th in np.linspace(0.08, 0.55, 48):
            f1 = f1_score(Ytr[iva, q], (p_cal >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_th = f1, th
        m.thresholds_.append(best_th)
    probs, preds = m.predict_proba(Xte), m.predict(Xte)
    return (Tv, b1, b2, b3), fi, {
        "mean_auc": float(np.mean([roc_auc_score(Yte[:, q], probs[:, q]) for q in range(5)])),
        "hamming_loss": float(hamming_loss(Yte, preds)),
        "subset_acc": float(accuracy_score(Yte, preds)),
        "micro_prec": float(precision_score(Yte, preds, average="micro", zero_division=0)),
        "micro_rec": float(recall_score(Yte, preds, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(Yte, preds, average="micro", zero_division=0)),
        "macro_prec": float(precision_score(Yte, preds, average="macro", zero_division=0)),
        "macro_rec": float(recall_score(Yte, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(Yte, preds, average="macro", zero_division=0)),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Supplementary Tables 1–3 sensitivity experiments.")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--labels-file", type=str, default="simulativeLabel_6.csv")
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    X_dum = pd.read_csv(os.path.join(args.data_dir, "emer_dum.csv")).iloc[:, 1:].values.astype(float)
    Y = pd.read_csv(os.path.join(args.data_dir, args.labels_file)).iloc[:, 1:].values.astype(int)
    splits = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_dum, Y))

    # Load precomputed DP orders if available, else compute per fold
    main_json = os.path.join(args.output_dir, "results_summary.json")
    if os.path.exists(main_json):
        dp_info = json.load(open(main_json, "r", encoding="utf-8"))["dp_orders"]
        dp_orders = [d["order"] for d in dp_info]
        dp_lams = [d["lambda"] for d in dp_info]
    else:
        dp_orders, dp_lams = [], []
        for fi, (tr, _) in enumerate(splits):
            Xtr = StandardScaler().fit_transform(X_dum[tr])
            o, l, _ = compute_dp_order(Xtr, Y[tr], seed=SEED + fi)
            dp_orders.append(o)
            dp_lams.append(l)

    LEARNERS = [
        "Logistic Regression", "Linear SVM", "GaussianNB", "LDA", "QDA",
        "Decision Tree", "Random Forest", "Extra Trees", "Gradient Boosting",
    ]
    l_res = []
    for lm in LEARNERS:
        l_res.extend(
            Parallel(n_jobs=min(5, args.n_jobs))(
                delayed(run_learner_task)(lm, fi, splits[fi][0], splits[fi][1], X_dum, Y, dp_orders[fi], dp_lams[fi])
                for fi in range(N_SPLITS)
            )
        )
    supp_t1 = {
        lm: {
            nm: {k: ci95_summary([it[2][nm][k] for it in l_res if it[0] == lm]) for k in ["auc", "prec", "sens", "f1"]}
            for nm in LABEL_NAMES
        }
        for lm in LEARNERS
    }
    supp_t2 = {
        lm: {
            k: float(np.mean([it[3][k] for it in l_res if it[0] == lm]))
            for k in ["hamming_loss", "subset_acc", "micro_prec", "micro_rec", "micro_f1", "macro_prec", "macro_rec", "macro_f1"]
        }
        for lm in LEARNERS
    }

    T_GRID, B1_GRID, B2_GRID, B3_VAL = [2, 5, 10, 20], [0.3, 0.5, 0.7], [1.0, 1.5, 2.0], 1.0
    h_tasks = [(Tv, b1, b2, B3_VAL, fi, splits[fi][0], splits[fi][1]) for Tv in T_GRID for b1 in B1_GRID for b2 in B2_GRID for fi in range(N_SPLITS)]
    h_res = Parallel(n_jobs=args.n_jobs)(
        delayed(run_hyperparam_task)(Tv, b1, b2, b3, fi, tr, te, X_dum, Y, dp_orders[fi], dp_lams[fi])
        for Tv, b1, b2, b3, fi, tr, te in h_tasks
    )
    supp_t3 = []
    for Tv in T_GRID:
        for b1 in B1_GRID:
            for b2 in B2_GRID:
                items = [x[2] for x in h_res if x[0] == (Tv, b1, b2, B3_VAL)]
                row = {"T": Tv, "B1": b1, "B2": b2, "B3": B3_VAL}
                for k in ["mean_auc", "hamming_loss", "subset_acc", "micro_prec", "micro_rec", "micro_f1", "macro_prec", "macro_rec", "macro_f1"]:
                    row[k] = float(np.mean([it[k] for it in items]))
                supp_t3.append(row)

    out_path = os.path.join(args.output_dir, "supp_part3_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"supp_table1": supp_t1, "supp_table2": supp_t2, "supp_table3": supp_t3}, f, indent=2)
    print(f"Saved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
