
import numpy as np
import lightgbm as lgb

print("LightGBM version:", lgb.__version__)

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 4))
X_val = rng.normal(size=(200, 4))

y = np.where(X[:, 0] > 0, "up", "down")
y_val = np.where(X_val[:, 0] > 0, "up", "down")

params = dict(
    n_estimators=10,
    verbosity=-1,
    random_state=0
)

# Old API
old_model = lgb.LGBMClassifier(**params)
old_model.fit(X, y, eval_set=[(X_val, y_val)])
print("Old API: succeeded")

# New API
new_model = lgb.LGBMClassifier(**params)

try:
    new_model.fit(X, y, eval_X=X_val, eval_y=y_val)
    print("New API: succeeded")
except ValueError as e:
    print("New API raised ValueError:", e)
