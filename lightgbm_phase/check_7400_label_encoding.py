
import numpy as np
import lightgbm as lgb

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 4))
X_val = rng.normal(size=(200, 4))

y = np.where(X[:, 0] > 0, 2, 1)
y_val = np.where(X_val[:, 0] > 0, 2, 1)

params = dict(
    n_estimators=10,
    verbosity=-1,
    random_state=0
)

# Reference: old API automatically encodes validation labels
old_model = lgb.LGBMClassifier(**params)
old_model.fit(
    X, y,
    eval_set=[(X_val, y_val)],
    eval_metric="binary_logloss"
)

# Test: manually encode labels from 1,2 to 0,1
fixed_model = lgb.LGBMClassifier(**params)
fixed_model.fit(
    X, y,
    eval_X=X_val,
    eval_y=y_val - 1,
    eval_metric="binary_logloss"
)

old_loss = old_model.evals_result_["valid_0"]["binary_logloss"][-1]
fixed_loss = fixed_model.evals_result_["valid_0"]["binary_logloss"][-1]

print("Old API loss:", old_loss)
print("New API with shifted labels:", fixed_loss)
print("Metrics match:", np.isclose(old_loss, fixed_loss))
