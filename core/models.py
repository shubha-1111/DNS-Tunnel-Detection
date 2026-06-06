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
        
        # Load thresholds from metadata or use defaults
        if self.metadata:
            self.xgb_low = self.metadata.get("gated_xgb_low", XGB_LOW)
            self.xgb_high = self.metadata.get("gated_xgb_high", XGB_HIGH)
            self.iso_threshold = self.metadata.get("iso_threshold", ISO_THRESHOLD)
        else:
            self.xgb_low = XGB_LOW
            self.xgb_high = XGB_HIGH
            self.iso_threshold = ISO_THRESHOLD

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
        # Ensure correct column order
        row = row.reindex(columns=FEATURE_NAMES, fill_value=0)

        # 1. XGBoost Score
        xgb_score = float(self.xgb.predict_proba(row)[0][1])

        # 2. Gated Logic
        decision_path = ""
        iso_score = 0.0
        final_label = ""
        risk_level = ""

        if xgb_score >= self.xgb_high:
            final_label = "Attack"
            risk_level = "High"
            decision_path = "XGBoost confident attack"
        elif xgb_score <= self.xgb_low:
            final_label = "Benign"
            risk_level = "Low"
            decision_path = "XGBoost confident benign"
        else:
            # Uncertain case: Use Isolation Forest
            if self.iso is not None:
                iso_score = float(self.iso.decision_function(row)[0])
                
                # Based on metadata and user example, higher iso_score (or positive) is anomaly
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
