import numpy as np
import xgboost as xgb

rng = np.random.default_rng(1)
n = 3000
X = rng.normal(size=(n, 5))
t = np.exp(2 + X[:, 0] + rng.normal(size=n))
c = rng.integers(1, 20, n)
event = np.ceil(t) <= c
lower = np.where(event, np.ceil(t) - 1, c).astype(float)
upper = np.where(event, np.ceil(t), np.inf)
dm = lambda: xgb.DMatrix(X, label_lower_bound=lower, label_upper_bound=upper)

params = {"objective": "survival:aft", "eval_metric": "aft-nloglik",
          "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.3,
          "max_depth": 3, "seed": 0}
ev = {}
d = dm()
bst = xgb.train(params, d, 50, evals=[(d, "train")], evals_result=ev, verbose_eval=False)
print("evals_result, last round:", ev["train"]["aft-nloglik"][-1])
print("Booster.eval:            ", bst.eval(dm()))

bst.set_param({"aft_loss_distribution_scale": 1.3})
print("Booster.eval + set_param:", bst.eval(dm()))

del params["eval_metric"]  # default metric
ev = {}
xgb.train(params, d, 50, evals=[(d, "train")], evals_result=ev, verbose_eval=False)
print("default metric, last round:", ev["train"]["aft-nloglik"][-1])