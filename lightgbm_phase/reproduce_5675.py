
import numpy as np
import lightgbm as lgb

print("LightGBM version:", lgb.__version__)

rng = np.random.default_rng(seed=123)
nrows = 1000
ncols = 20

X = rng.standard_normal(size=(nrows, ncols))
y_binary = (rng.random(size=nrows) <= 0.3).astype(np.float64)
y_multi = rng.integers(4, size=nrows)

model = lgb.LGBMClassifier(verbose=-1)

try:
    model.fit(X, y_multi)
    print("Multiclass fit succeeded.")

    model.fit(X, y_binary)
    print("Binary refit succeeded.")
except Exception as e:
    print("Error:", type(e).__name__, str(e))
