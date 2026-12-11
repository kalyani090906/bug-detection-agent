
import numpy as np
from xgboost import XGBClassifier


class FixedXGBClassifier(XGBClassifier):

    def predict_proba(self, X, **kwargs):
        # Use XGBoost's original implementation first
        proba = super().predict_proba(X, **kwargs)

        # Fix the one-class case
        if self.n_classes_ == 1:
            return np.ones((proba.shape[0], 1), dtype=proba.dtype)

        # Preserve normal binary/multiclass behaviour

        return proba
