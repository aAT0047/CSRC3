"""
Baseline Comparison Models:
  - Single-label surgical risk score predictor (RCRI, NSQIP, CCI, SURPAS, NELA,
    POSSUM, ASA, EuroSCORE, APACHE II, Mehta Score; Table 2)
  - Binary Relevance (BR), Label Powerset (LP), Classifier Chains (CC) (Table 3)
  - AdaBoost.C2 (Li et al., AAAI 2023) & Ensemble of Classifier Chains (ECC; Read et al., 2011)
"""
import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.multioutput import ClassifierChain


def fit_predict_single_label(Xtr, Ytr, Xte):
    """Independent single-label logistic risk model evaluated on a score-specific predictor subset."""
    probs = np.zeros((len(Xte), Ytr.shape[1]))
    for q in range(Ytr.shape[1]):
        clf = LR(C=1.0, solver="lbfgs", max_iter=200).fit(Xtr, Ytr[:, q])
        probs[:, q] = clf.predict_proba(Xte)[:, 1]
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


def fit_predict_br(Xtr, Ytr, Xte):
    """Binary Relevance (BR) baseline."""
    probs = np.zeros((len(Xte), Ytr.shape[1]))
    for q in range(Ytr.shape[1]):
        clf = LR(C=0.5, solver="lbfgs", max_iter=200).fit(Xtr, Ytr[:, q])
        probs[:, q] = clf.predict_proba(Xte)[:, 1]
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


def fit_predict_lp(Xtr, Ytr, Xte):
    """Label Powerset (LP) baseline."""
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
    """Standard Classifier Chains (CC) with fixed clinical order SL -> SSI -> Sepsis -> ODF -> Mortality."""
    cc = ClassifierChain(LR(C=0.5, solver="lbfgs", max_iter=200), order=[0, 1, 2, 3, 4], random_state=seed)
    cc.fit(Xtr, Ytr)
    return np.clip(cc.predict_proba(Xte), 1e-6, 1.0 - 1e-6)


class AdaBoostC2Model:
    """Multi-path AdaBoost.C2 baseline (Li, Zhu, & Wang, AAAI 2023)."""

    def __init__(self, T=10, delta=0.01, seed=42):
        self.T = T
        self.delta = delta
        self.seed = seed

    def fit(self, X, Y):
        self.Q = Y.shape[1]
        n = len(X)
        self.order_ = list(np.random.RandomState(self.seed).permutation(self.Q))
        Dst = np.ones((self.Q, n)) / n
        self.learners_, self.alphas_ = [], np.zeros((self.T, self.Q))
        for t in range(self.T):
            X_cur = np.array(X, dtype=float)
            r_learners = [None] * self.Q
            for qq in self.order_:
                clf = LR(C=0.01, solver="lbfgs", max_iter=200).fit(X_cur, Y[:, qq], sample_weight=Dst[qq] * n)
                r_learners[qq] = clf
                pred_tr = (clf.predict_proba(X_cur)[:, 1] >= 0.5).astype(int)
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
    """Ensemble of Classifier Chains (ECC; Read et al., Machine Learning 2011)."""

    def __init__(self, n_chains=10, seed=42):
        self.n_chains = n_chains
        self.seed = seed

    def fit(self, X, Y):
        self.chains_ = [
            ClassifierChain(LR(C=0.01, solver="lbfgs", max_iter=200), order="random", random_state=self.seed + i).fit(X, Y)
            for i in range(self.n_chains)
        ]
        return self

    def predict_proba(self, Xt):
        return np.clip(np.mean([c.predict_proba(Xt) for c in self.chains_], axis=0), 1e-6, 1.0 - 1e-6)
