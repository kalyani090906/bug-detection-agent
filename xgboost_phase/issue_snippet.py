import numpy as np, xgboost as xgb

X = np.random.default_rng(0).normal(size=(100, 4))
m = xgb.XGBClassifier(n_estimators=5).fit(X, np.zeros(100, dtype=int))
p = m.predict_proba(X[:3])
print(m.classes_, m.n_classes_, p.shape)