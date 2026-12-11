import sys
sys.path.insert(0, ".")
import numpy as np
from xgboost import XGBClassifier
from test_xgb_basics import make_data

X, _ = make_data(n_classes=2)

print("== Check 1: all 60 labels = 1 ==")
try:
    m1 = XGBClassifier(n_estimators=10, random_state=0).fit(X, np.ones(60, dtype=int))
    print("fit succeeded; classes_ =", m1.classes_)
except Exception as e:
    print("fit FAILED:", type(e).__name__ + ":", e)

print("== Check 2: all 60 labels = 0 ==")
m0 = XGBClassifier(n_estimators=10, random_state=0).fit(X, np.zeros(60, dtype=int))
print("model.classes_ =", m0.classes_)
print("model.n_classes_ =", m0.n_classes_)
print("model.predict_proba(X).shape =", m0.predict_proba(X).shape)
