"""
Core algorithms for Chain-SRM (CSRC3) and multi-label baselines.
Implements Algorithms 1 & 2 and Equations (1)–(9) from:
  "A Dynamic Chained Ensemble Learning Model for Surgical Risk Decision-Making:
   Optimizing Order-Sensitive Error Propagation"
"""
import numpy as np
from scipy.special import logit
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression as LR
from sklearn.svm import LinearSVC
from sklearn.multioutput import ClassifierChain
from sklearn.metrics import f1_score


def compute_dp_order(X_tr, Y_tr, seed=42):
    """
    Algorithm 2 (DP-order): Dynamic programming classifier chain order optimization
    minimizing cumulative inverse squared SVM margins O_opt = sum_q 1 / gamma_q^2
    (Main Paper Eqs. 3–7; Supplementary Materials Parts 1 & 4).

    Returns
    -------
    best_seq : list of int
        Optimal label permutation pi*.
    lam : np.ndarray of shape (Q,)
        Normalized label ordering weights lambda(q) (Eq. 7).
    best_cost : float
        Optimal cumulative cost O_opt (Eq. 6).
    """
    Q = Y_tr.shape[1]
    cache = {}

    def inv_margin_sq(mask, seq, q):
        key = (mask, q)
        if key not in cache:
            X_aug = X_tr if not seq else np.hstack([X_tr, Y_tr[:, seq]])
            clf = LinearSVC(C=0.5, max_iter=200, tol=1e-2, random_state=seed, dual=False)
            clf.fit(X_aug, Y_tr[:, q])
            cache[key] = float(np.sum(clf.coef_ ** 2))
        return cache[key]

    dp = {0: (0.0, [])}
    for _ in range(Q):
        ndp = {}
        for mask, (cost, seq) in dp.items():
            for q in range(Q):
                if mask & (1 << q):
                    continue
                nm = mask | (1 << q)
                c = cost + inv_margin_sq(mask, seq, q)
                if nm not in ndp or c < ndp[nm][0]:
                    ndp[nm] = (c, seq + [q])
        dp = ndp

    best_cost, best_seq = dp[(1 << Q) - 1]
    inv_m2 = np.zeros(Q)
    cur_mask = 0
    for pos, q in enumerate(best_seq):
        inv_m2[q] = inv_margin_sq(cur_mask, best_seq[:pos], q)
        cur_mask |= 1 << q
    lam = inv_m2 / np.sum(inv_m2)
    return best_seq, lam, best_cost


class ChainSRMModel:
    """
    Algorithm 1: Chain-based Surgical Risk Model (Chain-SRM / CSRC3).
    Integrates DP-order (Eqs. 3–7) and cost-sensitive Multi-label AdaCost (Eqs. 1–2, 8–9)
    within a unified asynchronous multi-path ensemble framework with log-odds aggregation
    and strictly out-of-fold Platt probability recalibration.
    """

    def __init__(
        self,
        T=10,
        beta_ok=0.7,
        beta_fn=2.0,
        beta_fp=1.0,
        delta=0.01,
        order="dp",
        calibrate=True,
        seed=42,
    ):
        self.T = T
        self.beta_ok = beta_ok
        self.beta_fn = beta_fn
        self.beta_fp = beta_fp
        self.delta = delta
        self.order_mode = order
        self.calibrate = calibrate
        self.seed = seed

    def _fit_boosting(self, X, Y, order, lam):
        Q = Y.shape[1]
        n = len(X)
        Dst = np.ones((Q, n)) / n
        learners = []
        alphas = np.zeros((self.T, Q))
        stopped = np.zeros(Q, dtype=bool)
        for t in range(self.T):
            X_cur = np.array(X, dtype=float)
            r_learners = [None] * Q
            for qq in order:
                if stopped[qq]:
                    p_tr = learners[-1][qq].predict_proba(X_cur)[:, 1]
                    r_learners[qq] = learners[-1][qq]
                    X_cur = np.hstack([X_cur, p_tr.reshape(-1, 1)])
                    continue
                clf = LR(C=0.5, solver="lbfgs", max_iter=300)
                clf.fit(X_cur, Y[:, qq], sample_weight=Dst[qq] * n)
                r_learners[qq] = clf
                p_tr = clf.predict_proba(X_cur)[:, 1]
                pred_tr = (p_tr >= 0.5).astype(int)
                y_true = Y[:, qq]
                err = float(np.sum(Dst[qq] * (pred_tr != y_true)))
                if err < self.delta:
                    alphas[t, qq] = 1.0
                    stopped[qq] = True
                elif err >= 0.5:
                    alphas[t, qq] = 0.0
                else:
                    yh = np.where(pred_tr == y_true, 1.0, -1.0)
                    beta = np.where(
                        pred_tr == y_true,
                        self.beta_ok,
                        np.where((y_true == 1) & (pred_tr == 0), self.beta_fn, self.beta_fp),
                    )
                    r_t = np.clip(float(np.sum(Dst[qq] * beta * yh)), 1e-4, 1.0 - 1e-4)
                    alpha = 0.5 * np.log((1.0 + r_t) / (1.0 - r_t))
                    alphas[t, qq] = alpha
                    # Eq. (8): exp(-lambda(q) * y * alpha * h); Eq. (9) sets lambda(q) = 1
                    Dst_new = Dst[qq] * beta * np.exp(-lam[qq] * alpha * yh)
                    Dst_new = np.clip(Dst_new, 1e-12, None)
                    Dst[qq] = Dst_new / np.sum(Dst_new)
                X_cur = np.hstack([X_cur, p_tr.reshape(-1, 1)])
            learners.append(r_learners)

        W = np.zeros_like(alphas)
        for q in range(Q):
            s = np.sum(np.abs(alphas[:, q]))
            W[:, q] = alphas[:, q] / s if s > 0 else np.eye(self.T)[0]
        return learners, W

    def _raw_scores(self, learners, W, order, Xt):
        Q = len(order)
        scores = np.zeros((len(Xt), Q))
        for t in range(self.T):
            X_cur = np.array(Xt, dtype=float)
            for qq in order:
                p_a = np.clip(learners[t][qq].predict_proba(X_cur)[:, 1], 1e-6, 1.0 - 1e-6)
                scores[:, qq] += W[t, qq] * logit(p_a)
                X_cur = np.hstack([X_cur, p_a.reshape(-1, 1)])
        return scores

    def _raw_predict(self, learners, W, order, Xt):
        sc = self._raw_scores(learners, W, order, Xt)
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(sc, -30, 30))), 1e-6, 1.0 - 1e-6)

    def fit(self, X, Y):
        self.Q = Y.shape[1]
        if self.order_mode == "dp":
            self.order_, self.lam_, self.opt_cost_ = compute_dp_order(X, Y, seed=self.seed)
        elif isinstance(self.order_mode, (list, tuple)):
            self.order_ = list(self.order_mode)
            self.lam_ = np.ones(self.Q)
        else:
            rng = np.random.RandomState(self.seed)
            self.order_ = list(rng.permutation(self.Q))
            self.lam_ = np.ones(self.Q)  # Eq. (9): lambda(q) = 1

        self.learners_, self.W_ = self._fit_boosting(X, Y, self.order_, self.lam_)
        if self.calibrate:
            oof_scores = np.zeros_like(Y, dtype=float)
            ikf = KFold(n_splits=3, shuffle=True, random_state=self.seed)
            for itr, iva in ikf.split(X):
                l_i, w_i = self._fit_boosting(X[itr], Y[itr], self.order_, self.lam_)
                oof_scores[iva] = self._raw_scores(l_i, w_i, self.order_, X[iva])
            self.calibrators_ = []
            self.thresholds_ = []
            for q in range(self.Q):
                cal = LR(C=10.0, solver="lbfgs").fit(oof_scores[:, [q]], Y[:, q])
                self.calibrators_.append(cal)
                p_cal = cal.predict_proba(oof_scores[:, [q]])[:, 1]
                best_th, best_f1 = 0.5, -1.0
                for th in np.linspace(0.08, 0.55, 48):
                    f1 = f1_score(Y[:, q], (p_cal >= th).astype(int), zero_division=0)
                    if f1 > best_f1:
                        best_f1, best_th = f1, th
                self.thresholds_.append(best_th)
        return self

    def predict_proba(self, Xt):
        if not self.calibrate:
            return self._raw_predict(self.learners_, self.W_, self.order_, Xt)
        sc = self._raw_scores(self.learners_, self.W_, self.order_, Xt)
        cal_probs = np.zeros_like(sc)
        for q in range(self.Q):
            cal_probs[:, q] = self.calibrators_[q].predict_proba(sc[:, [q]])[:, 1]
        return np.clip(cal_probs, 1e-6, 1.0 - 1e-6)

    def predict(self, Xt):
        probs = self.predict_proba(Xt)
        preds = np.zeros_like(probs, dtype=int)
        for q in range(self.Q):
            th = self.thresholds_[q] if self.calibrate else 0.5
            preds[:, q] = (probs[:, q] >= th).astype(int)
        return preds


class DynamicUpdateChainSRM:
    """
    Clinical-progression Chain-SRM supporting sequential postoperative risk updating
    (Table 4 of the main manuscript): conditions downstream learners on clinically
    observed upstream complications along SL -> SSI -> Sepsis -> ODF -> Mortality.
    """

    def __init__(self, T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, delta=0.01, seed=42):
        self.T = T
        self.beta_ok = beta_ok
        self.beta_fn = beta_fn
        self.beta_fp = beta_fp
        self.delta = delta
        self.seed = seed
        self.order_ = [0, 1, 2, 3, 4]

    def _fit_boost_teacher(self, X, Y):
        Q = Y.shape[1]
        n = len(X)
        Dst = np.ones((Q, n)) / n
        learners = []
        alphas = np.zeros((self.T, Q))
        stopped = np.zeros(Q, dtype=bool)
        for t in range(self.T):
            X_cur = np.array(X, dtype=float)
            rl = [None] * Q
            for qq in self.order_:
                if stopped[qq]:
                    rl[qq] = learners[-1][qq]
                    X_cur = np.hstack([X_cur, Y[:, [qq]].astype(float)])
                    continue
                clf = LR(C=0.5, solver="lbfgs", max_iter=300)
                clf.fit(X_cur, Y[:, qq], sample_weight=Dst[qq] * n)
                rl[qq] = clf
                p_tr = clf.predict_proba(X_cur)[:, 1]
                pred_tr = (p_tr >= 0.5).astype(int)
                err = float(np.sum(Dst[qq] * (pred_tr != Y[:, qq])))
                if err < self.delta:
                    alphas[t, qq] = 1.0
                    stopped[qq] = True
                elif err >= 0.5:
                    alphas[t, qq] = 0.0
                else:
                    yh = np.where(pred_tr == Y[:, qq], 1.0, -1.0)
                    beta = np.where(
                        pred_tr == Y[:, qq],
                        self.beta_ok,
                        np.where((Y[:, qq] == 1) & (pred_tr == 0), self.beta_fn, self.beta_fp),
                    )
                    r_t = np.clip(float(np.sum(Dst[qq] * beta * yh)), 1e-4, 1.0 - 1e-4)
                    alpha = 0.5 * np.log((1.0 + r_t) / (1.0 - r_t))
                    alphas[t, qq] = alpha
                    Dn = np.clip(Dst[qq] * beta * np.exp(-0.2 * alpha * yh), 1e-12, None)
                    Dst[qq] = Dn / np.sum(Dn)
                X_cur = np.hstack([X_cur, Y[:, [qq]].astype(float)])
            learners.append(rl)

        W = np.zeros_like(alphas)
        for q in range(Q):
            s = np.sum(np.abs(alphas[:, q]))
            W[:, q] = alphas[:, q] / s if s > 0 else np.eye(self.T)[0]
        return learners, W

    def _raw_scores_obs(self, learners, W, Xt, Yt_obs, obs_count):
        Q = len(self.order_)
        scores = np.zeros((len(Xt), Q))
        for t in range(self.T):
            X_cur = np.array(Xt, dtype=float)
            for pos, qq in enumerate(self.order_):
                p_a = np.clip(learners[t][qq].predict_proba(X_cur)[:, 1], 1e-6, 1.0 - 1e-6)
                scores[:, qq] += W[t, qq] * logit(p_a)
                if pos < obs_count:
                    X_cur = np.hstack([X_cur, Yt_obs[:, [qq]].astype(float)])
                else:
                    X_cur = np.hstack([X_cur, p_a.reshape(-1, 1)])
        return scores

    def fit(self, X, Y):
        self.Q = Y.shape[1]
        self.learners_, self.W_ = self._fit_boost_teacher(X, Y)
        self.cals_by_stage_ = {}
        ikf = KFold(n_splits=3, shuffle=True, random_state=self.seed)
        oof_by_stage = {k: np.zeros_like(Y, dtype=float) for k in range(1, self.Q)}
        for itr, iva in ikf.split(X):
            li, wi = self._fit_boost_teacher(X[itr], Y[itr])
            for k in range(1, self.Q):
                oof_by_stage[k][iva] = self._raw_scores_obs(li, wi, X[iva], Y[iva], obs_count=k)
        for k in range(1, self.Q):
            self.cals_by_stage_[k] = {}
            for q in range(k, self.Q):
                self.cals_by_stage_[k][q] = LR(C=10.0, solver="lbfgs").fit(oof_by_stage[k][:, [q]], Y[:, q])
        return self

    def predict_proba_stage(self, Xt, Yt_obs, obs_count):
        sc = self._raw_scores_obs(self.learners_, self.W_, Xt, Yt_obs, obs_count=obs_count)
        return {
            q: np.clip(self.cals_by_stage_[obs_count][q].predict_proba(sc[:, [q]])[:, 1], 1e-6, 1.0 - 1e-6)
            for q in range(obs_count, self.Q)
        }


class AdaBoostC2Model:
    """Multi-path AdaBoost.C2 baseline (Li, Zhu, & Wang, AAAI 2023)."""

    def __init__(self, T=10, delta=0.01, seed=42):
        self.T = T
        self.delta = delta
        self.seed = seed

    def fit(self, X, Y):
        self.Q = Y.shape[1]
        n = len(X)
        rng = np.random.RandomState(self.seed)
        self.order_ = list(rng.permutation(self.Q))
        Dst = np.ones((self.Q, n)) / n
        self.learners_ = []
        self.alphas_ = np.zeros((self.T, self.Q))
        for t in range(self.T):
            X_cur = np.array(X, dtype=float)
            r_learners = [None] * self.Q
            for qq in self.order_:
                clf = LR(C=0.01, solver="lbfgs", max_iter=200)
                clf.fit(X_cur, Y[:, qq], sample_weight=Dst[qq] * n)
                r_learners[qq] = clf
                p_tr = clf.predict_proba(X_cur)[:, 1]
                pred_tr = (p_tr >= 0.5).astype(int)
                err = float(np.sum(Dst[qq] * (pred_tr != Y[:, qq])))
                if err < self.delta or err >= 0.5:
                    self.alphas_[t, qq] = 0.0
                else:
                    alpha = 0.5 * np.log((1.0 - err) / err)
                    self.alphas_[t, qq] = alpha
                    yh = np.where(pred_tr == Y[:, qq], 1.0, -1.0)
                    Dst_new = Dst[qq] * np.exp(-alpha * yh)
                    Dst[qq] = Dst_new / np.sum(Dst_new)
                X_cur = np.hstack([X_cur, Y[:, [qq]]])
            self.learners_.append(r_learners)

        self.W_ = np.zeros_like(self.alphas_)
        for q in range(self.Q):
            s = np.sum(np.abs(self.alphas_[:, q]))
            self.W_[:, q] = self.alphas_[:, q] / s if s > 0 else np.eye(self.T)[0]
        return self

    def predict_proba(self, Xt):
        probs = np.zeros((len(Xt), self.Q))
        for t in range(self.T):
            X_cur = np.array(Xt, dtype=float)
            for qq in self.order_:
                p_a = self.learners_[t][qq].predict_proba(X_cur)[:, 1]
                probs[:, qq] += self.W_[t, qq] * p_a
                X_cur = np.hstack([X_cur, p_a.reshape(-1, 1)])
        return np.clip(probs, 1e-6, 1.0 - 1e-6)


class ECCModel:
    """Ensemble of Classifier Chains baseline (Read et al., Machine Learning 2011)."""

    def __init__(self, n_chains=10, seed=42):
        self.n_chains = n_chains
        self.seed = seed

    def fit(self, X, Y):
        self.chains_ = []
        for i in range(self.n_chains):
            cc = ClassifierChain(
                LR(C=0.01, solver="lbfgs", max_iter=200), order="random", random_state=self.seed + i
            )
            cc.fit(X, Y)
            self.chains_.append(cc)
        return self

    def predict_proba(self, Xt):
        return np.clip(np.mean([c.predict_proba(Xt) for c in self.chains_], axis=0), 1e-6, 1.0 - 1e-6)


def fit_predict_br(Xtr, Ytr, Xte):
    """Binary Relevance baseline."""
    probs = np.zeros((len(Xte), Ytr.shape[1]))
    for q in range(Ytr.shape[1]):
        clf = LR(C=0.5, solver="lbfgs", max_iter=200).fit(Xtr, Ytr[:, q])
        probs[:, q] = clf.predict_proba(Xte)[:, 1]
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


def fit_predict_lp(Xtr, Ytr, Xte):
    """Label Powerset baseline."""
    powers = 1 << np.arange(Ytr.shape[1])
    y_cls = (Ytr * powers).sum(axis=1)
    clf = LR(C=0.5, solver="lbfgs", max_iter=200).fit(Xtr, y_cls)
    cls_probs = clf.predict_proba(Xte)
    probs = np.zeros((len(Xte), Ytr.shape[1]))
    for idx, c in enumerate(clf.classes_):
        for q in range(Ytr.shape[1]):
            if (int(c) >> q) & 1:
                probs[:, q] += cls_probs[:, idx]
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


def fit_predict_cc(Xtr, Ytr, Xte, seed=42):
    """Standard Classifier Chains baseline with fixed clinical order [0, 1, 2, 3, 4]."""
    cc = ClassifierChain(LR(C=0.5, solver="lbfgs", max_iter=200), order=[0, 1, 2, 3, 4], random_state=seed)
    cc.fit(Xtr, Ytr)
    return np.clip(cc.predict_proba(Xte), 1e-6, 1.0 - 1e-6)
