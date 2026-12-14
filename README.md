# Chain-SRM (`CSRC3`): A Dynamic Chained Ensemble Learning Model for Surgical Risk Decision-Making

Official reference implementation for:

> **A Dynamic Chained Ensemble Learning Model for Surgical Risk Decision-Making: Optimizing Order-Sensitive Error Propagation**  
> Tianci Wang, Xin Lai\*, Jiayin Wang, Xiaoyan Zhu, Yuqian Liu, Yuewen Liu, Paul B.S. Lai, Sunny Yue Sun Cheung

*(Note: This repository was originally created under the working name `CSRC3` and provides the complete, reproducible reference implementation of the **Chain-based Surgical Risk Model (Chain-SRM)** framework.)*

---

## Overview

Postoperative adverse events—such as **Suture Leakage (SL)**, **Surgical Site Infection (SSI)**, **Sepsis**, **Organ Dysfunction and Failure (ODF)**, and **Mortality**—rarely occur in isolation; instead, they unfold as heterogeneous, cascading complication chains under severe (<10%) class imbalance. **Chain-SRM** integrates two core algorithmic modules within a unified asynchronous multi-path ensemble framework:

1. **Dynamic Programming Classifier Chain Order Optimization (DP-order, Algorithm 2, Eqs. 3–7):** Estimates per-label classification margins $\gamma_q = 1 / \|w_q\|$ via linear SVM and uses dynamic programming to find the label sequence $\pi^*$ minimizing cumulative inverse squared margin cost $O_{\mathrm{opt}} = \min_q V(q, Q)$, yielding normalized label ordering weights $\lambda(q) = \frac{1/\gamma_q^2}{\sum_{k=1}^Q 1/\gamma_k^2}$.
2. **Cost-Sensitive Multi-Label AdaCost Module (Algorithm 1, Eqs. 1–2, 8–9):** Executes asynchronous multi-path boosting along $\pi^*$ with label-specific sample distributions $\mathcal{D}_{t,q}(i)$, asymmetric misclassification penalties $\beta(\mathrm{sign}(y_{iq} h_{tq}(x_i)), c_i)$ parameterized by $(B_1, B_2, B_3)$, log-odds ensemble aggregation, and strictly out-of-fold Platt probability recalibration.

---

## Repository Structure

```text
CSRC3/
├── chain_srm/                    # Clean modular Chain-SRM package (Algorithms 1 & 2, Eqs. 1–9)
│   ├── __init__.py
│   ├── model.py                  # DP-order, ChainSRMModel, DynamicUpdateChainSRM, AdaBoostC2, ECC, BR, LP, CC
│   ├── metrics.py                # 95% CI summaries & Hosmer-Lemeshow calibration test (Eqs. S1–S2)
│   └── features.py               # SOMIP clinical predictor blocks & 10 published single-label score subsets
├── run_demo.py                   # 5-second self-contained quickstart demo (synthetic cascade data)
├── run_main_benchmarks.py        # Reproduces Tables 2, 3, and 5 (leak-free 5-fold CV)
├── run_dynamic_updating.py       # Reproduces Table 4 (BR static vs. Chain-SRM dynamic postoperative updating)
├── run_sensitivity_analysis.py   # Reproduces Supplementary Tables 1–3 (base learners & T/B1/B2/B3 grid)
├── results/                      # Verified aggregate JSON results (no patient-level data)
│   ├── results_summary.json
│   └── supp_part3_results.json
├── CSRC3/                        # Legacy early-prototype scripts (retained for historical reference)
├── ECC/                          # Legacy ECC baseline prototype
├── GBDTCC/                       # Legacy GBDT-CC prototype
├── requirements.txt
└── README.md
```

---

## Installation & Quickstart

```bash
pip install -r requirements.txt

# Verify installation in ~5 seconds on self-contained synthetic data (no restricted clinical data needed):
python run_demo.py
```

---

## Reproducing Paper Experiments (SOMIP Cohort)

Because patient-level clinical records from the Hong Kong Hospital Authority **Surgical Outcomes Monitoring and Improvement Program (SOMIP)** are restricted under ethics approval (CREC Ref No. 2015.522), raw patient CSVs are excluded from this repository. Authorized researchers with access to the SOMIP files (`emer_dum.csv`, `emer_0912_with_survival.csv`, and the 5-complication binary outcome CSV) can place them under `./data/` and run the full leak-free 5-fold cross-validation suite:

```bash
# 1. Tables 2, 3, and 5 (Single-label scores, Multi-label baselines, 35->5 Feature H-L Calibration)
python run_main_benchmarks.py --data-dir ./data --output-dir ./results --n-jobs 8

# 2. Table 4 (Joint Multi-Label Consistency & Dynamic Postoperative Risk Updating: BR vs. Chain-SRM)
python run_dynamic_updating.py --data-dir ./data --output-dir ./results --n-jobs 5

# 3. Supplementary Tables 1–3 (9 Base Learners & 36 Hyperparameter Configurations)
python run_sensitivity_analysis.py --data-dir ./data --output-dir ./results --n-jobs 8
```

---

## Summary of Verified 5-Fold Cross-Validation Results (`results/`)

| Evaluation | Key Verified Findings (Leak-Free 5-Fold CV, $N = 15,506$) |
| :--- | :--- |
| **Table 2 (vs. 10 Clinical Risk Scores)** | Chain-SRM achieves AUC **0.85–0.87**, Sensitivity **0.53–0.58**, F1 **0.41–0.47** vs. RCRI/NSQIP/CCI/SURPAS/NELA/POSSUM/ASA/EuroSCORE/APACHE II/Mehta Score (AUC 0.69–0.84, Sensitivity 0.00–0.16, F1 0.00–0.25). |
| **Table 3 (vs. Multi-Label Baselines)** | Chain-SRM matches/exceeds BR/LP/CC/AdaBoost.C2 on AUC (**0.85–0.87**), more than doubles minority Sensitivity (**0.53–0.58** vs. 0.19–0.30) and achieves top F1 (**0.41–0.47** vs. 0.29–0.39) with 5/5 full-feature H-L calibration pass ($P = 0.16\text{–}0.25$). |
| **Table 4 (Dynamic Postoperative Updating)** | Once upstream complications are clinically observed (Stages t1–t4), independent BR stays frozen at AUC **0.862–0.869** (PR-AUC 0.453–0.459), whereas Chain-SRM elevates downstream AUC to **0.945–0.998**, PR-AUC to **0.816–0.981**, and cuts Brier error by **56.3%–91.3%**. |
| **Table 5 (Calibration Stress Test, 35→5 Features)** | `Chain-SRM order` passes **36/45 (80.0%)** H-L tests ($P \ge 0.05$) vs. `Chain-SRM random` **21/45 (46.7%)**, `AdaBoost.C2` **0/45**, and `ECC` **0/45**. |

---

## License & Usage

Released for **academic and non-commercial research use only**. If you use this code, please cite the accompanying manuscript.
