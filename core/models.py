import joblib
import numpy as np
import pandas as pd
from core.config import (
    MODEL_PATH_XGB, MODEL_PATH_ISO, MODEL_PATH_METADATA,
    XGB_LOW, XGB_HIGH, ISO_THRESHOLD,
    FEATURE_NAMES
)

class HybridGatedModel:
    def __init__(self):
        self.xgb = self._load_model(MODEL_PATH_XGB)
        self.iso = self._load_model(MODEL_PATH_ISO)
        self.metadata = self._load_metadata(MODEL_PATH_METADATA)

        # Load thresholds from metadata or fall back to config
        if self.metadata:
            self.xgb_low = self.metadata.get("gated_xgb_low", XGB_LOW)
            self.xgb_high = self.metadata.get("gated_xgb_high", XGB_HIGH)
            self.iso_threshold = self.metadata.get("iso_threshold", ISO_THRESHOLD)
        else:
            self.xgb_low = XGB_LOW
            self.xgb_high = XGB_HIGH
            self.iso_threshold = ISO_THRESHOLD

        # --- TUNED THRESHOLDS (override metadata if needed) ---
        # Lower XGB_LOW so borderline suspicious queries aren't dismissed immediately
        self.xgb_low = min(self.xgb_low, 0.12)
        # ISO anomaly override threshold — flag if ISO score is above this
        # even when XGBoost says benign
        self.iso_override_threshold = 0.02

    def _load_model(self, path):
        if path.exists():
            try:
                return joblib.load(path)
            except Exception as e:
                print(f"Error loading model {path}: {e}")
        return None

    def _load_metadata(self, path):
        if path.exists():
            try:
                import json
                with open(path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading metadata {path}: {e}")
        return None

    def predict(self, features):
        if self.xgb is None:
            return {"error": "XGBoost model not loaded"}

        # Prepare input
        row = pd.DataFrame([features])
        row = row.reindex(columns=FEATURE_NAMES, fill_value=0)

        # 1. XGBoost Score
        xgb_score = float(self.xgb.predict_proba(row)[0][1])

        # 2. Isolation Forest Score
        iso_score = 0.0
        if self.iso is not None:
            iso_score = float(self.iso.decision_function(row)[0])

        # 3. Gated Decision Logic
        decision_path = ""
        final_label = ""
        risk_level = ""

        if xgb_score >= self.xgb_high:
            # XGBoost confidently says tunnel
            final_label = "Attack"
            risk_level = "High"
            decision_path = "XGBoost confident attack"

        elif xgb_score <= self.xgb_low:
            # XGBoost says benign — but check ISO override
            if self.iso is not None and iso_score >= self.iso_override_threshold:
                final_label = "Attack"
                risk_level = "Medium"
                decision_path = "XGBoost benign overridden by IsolationForest anomaly"
            else:
                final_label = "Benign"
                risk_level = "Low"
                decision_path = "XGBoost confident benign"

        else:
            # Uncertain zone — let ISO decide
            if self.iso is not None:
                if iso_score >= self.iso_threshold:
                    final_label = "Attack"
                    risk_level = "Medium"
                    decision_path = "XGBoost uncertain, IsolationForest anomaly"
                else:
                    final_label = "Benign"
                    risk_level = "Medium"
                    decision_path = "XGBoost uncertain, IsolationForest normal"
            else:
                final_label = "Attack" if xgb_score > 0.5 else "Benign"
                risk_level = "Medium"
                decision_path = "XGBoost uncertain (ISO model missing)"

        return {
            "label": final_label,
            "risk_level": risk_level,
            "xgb_score": round(xgb_score, 4),
            "iso_score": round(iso_score, 4),
            "decision_path": decision_path,
            "features": features
        }
