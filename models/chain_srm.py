"""
Proposed Algorithm: Chain-based Surgical Risk Model (Chain-SRM / CSRC3).
Implements:
  - Algorithm 2 (DP-order, Eqs. 3–7): Dynamic programming classifier chain order optimization.
  - Algorithm 1 (Chain-SRM, Eqs. 1–2, 8–9): Asynchronous multi-path AdaCost boosting with
    margin-based label ordering weights lambda(q), log-odds aggregation, and out-of-fold
    Platt recalibration.
  - DynamicUpdateChainSRM (Table 4): Sequential postoperative risk updating conditioned on
    clinically observed upstream complications.
"""
import numpy as np
from scipy.special import logit, expit
from sklearn.model_selection import KFold, train_test_split
from sklearn.linear_model import LogisticRegression as LR
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score


def compute_dp_order(X_tr, Y_tr, seed=42):
    """Algorithm 2 (DP-order): find optimal chain order pi* minimizing O_opt = sum 1 / gamma_q^2."""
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


def _predict_prob(clf, X):
    p = clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else expit(clf.decision_function(X))
    return np.clip(p, 1e-6, 1.0 - 1e-6)


class ChainSRMModel:
    """Algorithm 1: Chain-SRM multi-path cost-sensitive ensemble with DP-order and OOF calibration."""

    def __init__(
        self,
        T=10,
        beta_ok=0.7,
        beta_fn=2.0,
        beta_fp=1.0,
        delta=0.01,
        order="dp",
        calibrate=True,
        base_learner_fn=None,
        cal_cv=3,
        seed=42,
    ):
        self.T = T
        self.beta_ok = beta_ok
        self.beta_fn = beta_fn
        self.beta_fp = beta_fp
        self.delta = delta
        self.order_mode = order
        self.calibrate = calibrate
        self.base_learner_fn = base_learner_fn
        self.cal_cv = cal_cv
        self.seed = seed

    def _make_learner(self, step_seed):
        if self.base_learner_fn is not None:
            return self.base_learner_fn(step_seed)
        return LR(C=0.5, solver="lbfgs", max_iter=300), True

    def _fit_boosting(self, X, Y, order, lam):
        Q, n = Y.shape[1], len(X)
        Dst = np.ones((Q, n)) / n
        learners, alphas, stopped = [], np.zeros((self.T, Q)), np.zeros(Q, dtype=bool)
        for t in range(self.T):
            X_cur = np.array(X, dtype=float)
            r_learners = [None] * Q
            for qq in order:
                if stopped[qq]:
                    p_tr = _predict_prob(learners[-1][qq], X_cur)
                    r_learners[qq] = learners[-1][qq]
                    X_cur = np.hstack([X_cur, p_tr.reshape(-1, 1)])
                    continue
                clf, supports_sw = self._make_learner(self.seed + t * 7 + qq)
                if supports_sw:
                    clf.fit(X_cur, Y[:, qq], sample_weight=Dst[qq] * n)
                else:
                    idx = np.random.RandomState(self.seed + t * 13 + qq).choice(n, size=n, replace=True, p=Dst[qq])
                    clf.fit(X_cur[idx], Y[idx, qq])
                r_learners[qq] = clf
                p_tr = _predict_prob(clf, X_cur)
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
                    Dst_new = np.clip(Dst[qq] * beta * np.exp(-lam[qq] * alpha * yh), 1e-12, None)
                    Dst[qq] = Dst_new / np.sum(Dst_new)
                X_cur = np.hstack([X_cur, p_tr.reshape(-1, 1)])
            learners.append(r_learners)

        W = np.zeros_like(alphas)
        for q in range(Q):
            s = np.sum(np.abs(alphas[:, q]))
            W[:, q] = alphas[:, q] / s if s > 0 else np.eye(self.T)[0]
        return learners, W

    def _raw_scores(self, learners, W, order, Xt):
        scores = np.zeros((len(Xt), len(order)))
        for t in range(self.T):
            X_cur = np.array(Xt, dtype=float)
            for qq in order:
                p_a = _predict_prob(learners[t][qq], X_cur)
                scores[:, qq] += W[t, qq] * logit(p_a)
                X_cur = np.hstack([X_cur, p_a.reshape(-1, 1)])
        return scores

    def _raw_predict(self, learners, W, order, Xt):
        sc = self._raw_scores(learners, W, order, Xt)
        return np.clip(expit(np.clip(sc, -30, 30)), 1e-6, 1.0 - 1e-6)

    def fit(self, X, Y, precomputed_order=None, precomputed_lam=None):
        self.Q = Y.shape[1]
        if precomputed_order is not None and precomputed_lam is not None:
            self.order_ = list(precomputed_order)
            self.lam_ = np.asarray(precomputed_lam, dtype=float)
        elif self.order_mode == "dp":
            self.order_, self.lam_, self.opt_cost_ = compute_dp_order(X, Y, seed=self.seed)
        elif isinstance(self.order_mode, (list, tuple)):
            self.order_ = list(self.order_mode)
            self.lam_ = np.ones(self.Q)
        else:
            self.order_ = list(np.random.RandomState(self.seed).permutation(self.Q))
            self.lam_ = np.ones(self.Q)  # Eq. (9) ablation: lambda(q) = 1

        self.learners_, self.W_ = self._fit_boosting(X, Y, self.order_, self.lam_)
        if self.calibrate:
            if self.cal_cv and self.cal_cv >= 2:
                cal_scores, cal_Y = np.zeros_like(Y, dtype=float), Y
                for itr, iva in KFold(n_splits=self.cal_cv, shuffle=True, random_state=self.seed).split(X):
                    li, wi = self._fit_boosting(X[itr], Y[itr], self.order_, self.lam_)
                    cal_scores[iva] = self._raw_scores(li, wi, self.order_, X[iva])
            else:
                itr, iva = train_test_split(np.arange(len(X)), test_size=0.25, random_state=self.seed)
                li, wi = self._fit_boosting(X[itr], Y[itr], self.order_, self.lam_)
                cal_scores, cal_Y = self._raw_scores(li, wi, self.order_, X[iva]), Y[iva]

            self.calibrators_, self.thresholds_ = [], []
            for q in range(self.Q):
                cal = LR(C=10.0, solver="lbfgs").fit(cal_scores[:, [q]], cal_Y[:, q])
                self.calibrators_.append(cal)
                p_cal = cal.predict_proba(cal_scores[:, [q]])[:, 1]
                best_th, best_f1 = 0.5, -1.0
                for th in np.linspace(0.08, 0.55, 48):
                    f1 = f1_score(cal_Y[:, q], (p_cal >= th).astype(int), zero_division=0)
                    if f1 > best_f1:
                        best_f1, best_th = f1, th
                self.thresholds_.append(best_th)
        return self

    def predict_proba(self, Xt):
        if not self.calibrate:
            return self._raw_predict(self.learners_, self.W_, self.order_, Xt)
        sc = self._raw_scores(self.learners_, self.W_, self.order_, Xt)
        probs = np.zeros_like(sc)
        for q in range(self.Q):
            probs[:, q] = self.calibrators_[q].predict_proba(sc[:, [q]])[:, 1]
        return np.clip(probs, 1e-6, 1.0 - 1e-6)

    def predict(self, Xt):
        probs = self.predict_proba(Xt)
        return np.column_stack(
            [(probs[:, q] >= (self.thresholds_[q] if self.calibrate else 0.5)).astype(int) for q in range(self.Q)]
        )


class DynamicUpdateChainSRM:
    """Sequential postoperative Chain-SRM updating downstream risks as upstream complications occur."""

    def __init__(self, T=10, beta_ok=0.7, beta_fn=2.0, beta_fp=1.0, delta=0.01, seed=42):
        self.T = T
        self.beta_ok = beta_ok
        self.beta_fn = beta_fn
        self.beta_fp = beta_fp
        self.delta = delta
        self.seed = seed
        self.order_ = [0, 1, 2, 3, 4]

    def _fit_boost_teacher(self, X, Y):
        Q, n = Y.shape[1], len(X)
        Dst = np.ones((Q, n)) / n
        learners, alphas, stopped = [], np.zeros((self.T, Q)), np.zeros(Q, dtype=bool)
        for t in range(self.T):
            X_cur = np.array(X, dtype=float)
            rl = [None] * Q
            for qq in self.order_:
                if stopped[qq]:
                    rl[qq] = learners[-1][qq]
                    X_cur = np.hstack([X_cur, Y[:, [qq]].astype(float)])
                    continue
                clf = LR(C=0.5, solver="lbfgs", max_iter=300).fit(X_cur, Y[:, qq], sample_weight=Dst[qq] * n)
                rl[qq] = clf
                pred_tr = (clf.predict_proba(X_cur)[:, 1] >= 0.5).astype(int)
                err = float(np.sum(Dst[qq] * (pred_tr != Y[:, qq])))
                if err < self.delta:
                    alphas[t, qq], stopped[qq] = 1.0, True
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
        scores = np.zeros((len(Xt), len(self.order_)))
        for t in range(self.T):
            X_cur = np.array(Xt, dtype=float)
            for pos, qq in enumerate(self.order_):
                p_a = _predict_prob(learners[t][qq], X_cur)
                scores[:, qq] += W[t, qq] * logit(p_a)
                X_cur = np.hstack([X_cur, Yt_obs[:, [qq]].astype(float) if pos < obs_count else p_a.reshape(-1, 1)])
        return scores

    def fit(self, X, Y):
        self.Q = Y.shape[1]
        self.learners_, self.W_ = self._fit_boost_teacher(X, Y)
        self.cals_by_stage_ = {}
        oof_by_stage = {k: np.zeros_like(Y, dtype=float) for k in range(1, self.Q)}
        for itr, iva in KFold(n_splits=3, shuffle=True, random_state=self.seed).split(X):
            li, wi = self._fit_boost_teacher(X[itr], Y[itr])
            for k in range(1, self.Q):
                oof_by_stage[k][iva] = self._raw_scores_obs(li, wi, X[iva], Y[iva], obs_count=k)
        for k in range(1, self.Q):
            self.cals_by_stage_[k] = {
                q: LR(C=10.0, solver="lbfgs").fit(oof_by_stage[k][:, [q]], Y[:, q])
                for q in range(k, self.Q)
            }
        return self

    def predict_proba_stage(self, Xt, Yt_obs, obs_count):
        sc = self._raw_scores_obs(self.learners_, self.W_, Xt, Yt_obs, obs_count=obs_count)
        return {
            q: np.clip(self.cals_by_stage_[obs_count][q].predict_proba(sc[:, [q]])[:, 1], 1e-6, 1.0 - 1e-6)
            for q in range(obs_count, self.Q)
        }
