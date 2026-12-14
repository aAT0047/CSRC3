"""
Chain-SRM (CSRC3): A Dynamic Chained Ensemble Learning Model for Surgical Risk
Decision-Making: Optimizing Order-Sensitive Error Propagation.
"""
from .metrics import ci95_summary, hl_test
from .model import (
    compute_dp_order,
    ChainSRMModel,
    DynamicUpdateChainSRM,
    AdaBoostC2Model,
    ECCModel,
    fit_predict_br,
    fit_predict_lp,
    fit_predict_cc,
)
from .features import LABEL_NAMES, CLINICAL_35_SPECS, EXTRA_SPECS, SINGLE_LABEL_SCORES, build_clinical_feature_blocks

__all__ = [
    "LABEL_NAMES",
    "CLINICAL_35_SPECS",
    "EXTRA_SPECS",
    "SINGLE_LABEL_SCORES",
    "build_clinical_feature_blocks",
    "ci95_summary",
    "hl_test",
    "compute_dp_order",
    "ChainSRMModel",
    "DynamicUpdateChainSRM",
    "AdaBoostC2Model",
    "ECCModel",
    "fit_predict_br",
    "fit_predict_lp",
    "fit_predict_cc",
]
