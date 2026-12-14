# Chain-SRM (`CSRC3`)

Reference implementation for:

> **A Dynamic Chained Ensemble Learning Model for Surgical Risk Decision-Making: Optimizing Order-Sensitive Error Propagation**  
> Tianci Wang, Xin Lai\*, Jiayin Wang, Xiaoyan Zhu, Yuqian Liu, Yuewen Liu, Paul B.S. Lai, Sunny Yue Sun Cheung

## Project Structure

```text
CSRC3/
├── data/
│   └── dataset.py            # SOMIP feature loading, 10 risk score subsets, and quickstart demo data
├── models/
│   ├── chain_srm.py          # Proposed algorithm: DP-order (Algorithm 2), Chain-SRM (Algorithm 1), DynamicUpdateChainSRM
│   └── baselines.py          # Comparison baselines: 10 single-label clinical scores, BR, LP, CC, AdaBoost.C2, ECC
├── evaluation/
│   └── metrics.py            # AUC, PR-AUC, Precision, Sensitivity, F1 (95% CI), Brier, Exact Match, H-L calibration
├── run_experiments.py        # Unified runner (--mode demo | main | dynamic | sensitivity | all)
├── results/                  # Verified aggregate JSON results (no patient-level records)
│   ├── results_summary.json
│   └── supp_part3_results.json
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Self-contained 5-second demo (no restricted clinical data required)
python run_experiments.py --mode demo

# 2. Reproduce full paper benchmarks with authorized SOMIP data placed in ./data/
python run_experiments.py --mode all --data-dir ./data --output-dir ./results --n-jobs 8
```

Individual benchmark modes:
- `--mode main`: Tables 2, 3, and 5 (10 single-label scores, multi-label baselines, 35→5 feature Hosmer-Lemeshow calibration)
- `--mode dynamic`: Table 4 (joint multi-label consistency & postoperative dynamic risk updating: BR vs. Chain-SRM)
- `--mode sensitivity`: Supplementary Tables 1–3 (9 base learners & 36 hyperparameter configurations)

## Data Privacy & License

Patient-level records from the Hong Kong SOMIP database (CREC Ref No. 2015.522) are excluded from this repository. Released for academic research use only.
