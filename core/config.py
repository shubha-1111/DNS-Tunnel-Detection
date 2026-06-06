import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Model Paths (Now local to the current project folder)
MODEL_PATH_XGB = BASE_DIR / "xgboost_dns_model.joblib"
MODEL_PATH_ISO = BASE_DIR / "isolation_forest_dns_model.joblib"
MODEL_PATH_METADATA = BASE_DIR / "gated_hybrid_metadata.json"

# Gated Fusion Thresholds (from metadata)
XGB_LOW = 0.3
XGB_HIGH = 0.7
ISO_THRESHOLD = 0.05098

# Feature List (25 features from metadata)
FEATURE_NAMES = [
    "query_len",
    "num_labels",
    "longest_label",
    "avg_label_len",
    "entropy",
    "digit_ratio",
    "alpha_ratio",
    "unique_char_ratio",
    "vowel_ratio",
    "dash_count",
    "underscore_count",
    "dot_count",
    "max_digit_run",
    "max_alpha_run",
    "leftmost_label_len",
    "subdomain_depth",
    "subdomain_len_before_domain",
    "hex_ratio",
    "base32_ratio",
    "longest_consonant_run",
    "repeated_label_count",
    "suspicious_label_count",
    "digit_alpha_ratio",
    "bigram_diversity",
    "trigram_diversity"
]

# Legacy fallback
DEFAULT_DECISION_THRESHOLD = 0.5
