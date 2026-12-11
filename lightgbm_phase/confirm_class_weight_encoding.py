
import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import numpy as np

print("LightGBM:", lgb.__version__)

X, y = make_classification(
    n_samples=240, n_features=10, n_informative=5,
    n_redundant=2, random_state=42
)
y += 1  # Labels 1 and 2

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

params = dict(
    n_estimators=30, learning_rate=0.1,
    verbosity=-1, random_state=42, n_jobs=1
)
cw = {1: 1.0, 2: 4.0}

# 1. Old API: expected to succeed
old = lgb.LGBMClassifier(**params).fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_class_weight=[cw]
)

# 2. New API with original labels: expected to raise ValueError
try:
    lgb.LGBMClassifier(**params).fit(
        X_train, y_train,
        eval_X=X_val, eval_y=y_val,
        eval_class_weight=[cw]
    )
except ValueError as e:
    print("New API:", e)

# 3. New API with shifted evaluation labels: expected to succeed
shifted = lgb.LGBMClassifier(**params).fit(
    X_train, y_train,
    eval_X=X_val, eval_y=y_val - 1,
    eval_class_weight=[cw]
)

loss = lambda m: m.evals_result_["valid_0"]["binary_logloss"][-1]
print("Old API loss:", loss(old))
print("Shifted-label API loss:", loss(shifted))
print("Losses match:", np.isclose(loss(old), loss(shifted)))
