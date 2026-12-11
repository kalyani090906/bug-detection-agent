
import numpy as np
import xgboost as xgb
from xgboost import XGBClassifier

X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
y = np.array([0, 0, 0, 0])

model = XGBClassifier()
model.fit(X, y)

proba = model.predict_proba(X)

print("XGBoost version:", xgb.__version__)
print("classes_:", model.classes_)
print("n_classes_:", model.n_classes_)
print("predict_proba shape:", proba.shape)
print("predict_proba values:\n", proba)

# Expected: predict_proba.shape[1] == len(classes_), or a clear error.




# Expected: one probability column for the single class.
# Got: two probability columns, even though classes_ contains only [0].