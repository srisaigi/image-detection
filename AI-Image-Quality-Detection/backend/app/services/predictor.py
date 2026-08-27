import os
import numpy as np
import joblib
from pathlib import Path
from .feature_extraction import extract_features

MODEL_PATH = Path(__file__).resolve().parent / ".." / "ml" / "trained_model.pkl"

CLASS_MAP = {0: "ACCEPTABLE", 1: "DEGRADED", 2: "DEFECTIVE"}

class Predictor:
    def __init__(self):
        self.model = None
        p = MODEL_PATH
        if p.exists():
            try:
                self.model = joblib.load(str(p))
            except Exception:
                self.model = None

    def pil_to_np(self, pil_img):
        arr = np.array(pil_img)
        return arr

    def _features_to_vector(self, features: dict):
        keys = ["sharpness","brightness","contrast","noise","entropy","edge_density","saturation_mean","saturation_var","dark_ratio","bright_ratio"]
        return np.array([features.get(k, 0.0) for k in keys], dtype=float).reshape(1, -1)

    def predict(self, features: dict):
        vec = self._features_to_vector(features)
        if self.model is None:
            # fallback simple rule
            score = max(0, min(100, 100 - (100 - features["sharpness"]/5) - features["noise"]))
            label = "ACCEPTABLE" if score > 70 else ("DEGRADED" if score > 35 else "DEFECTIVE")
            return {"label": label, "score": float(score), "probability": 0.6}

        probs = self.model.predict_proba(vec)[0]
        cls = int(self.model.predict(vec)[0])
        prob = float(probs.max())
        score = float(prob * 100)
        return {"label": CLASS_MAP.get(cls, "DEGRADED"), "score": score, "probability": prob}
