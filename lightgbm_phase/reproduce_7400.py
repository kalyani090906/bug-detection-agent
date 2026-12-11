
import numpy as np
import lightgbm as lgb

print("LightGBM version:", lgb.__version__)

rng = np.random.default_rng(0)

X = rng.normal(size=(500, 4))
X_val = rng.normal(size=(200, 4))

# Use labels 1 and 2 instead of 0 and 1
y = np.where(X[:, 0] > 0, 2, 1)
y_val = np.where(X_val[:, 0] > 0, 2, 1)

params = dict(
    n_estimators=10,
    verbosity=-1,
    random_state=0
)

# Old validation API
old_model = lgb.LGBMClassifier(**params)
old_model.fit(
    X, y,
    eval_set=[(X_val, y_val)],
    eval_metric="binary_logloss"
)

# New validation API
new_model = lgb.LGBMClassifier(**params)
new_model.fit(
    X, y,
    eval_X=X_val,
    eval_y=y_val,
    eval_metric="binary_logloss"
)

old_metric = old_model.evals_result_["valid_0"]["binary_logloss"][-1]
new_metric = new_model.evals_result_["valid_0"]["binary_logloss"][-1]

print("Old API validation loss:", old_metric)
print("New API validation loss:", new_metric)
print(
    "Predictions identical:",
    np.array_equal(old_model.predict(X_val), new_model.predict(X_val))
)
