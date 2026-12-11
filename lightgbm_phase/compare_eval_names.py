
import numpy as np
import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

print("LightGBM version:", lgb.__version__)

X, y = make_classification(
    n_samples=200,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    random_state=42,
)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

params = dict(
    n_estimators=30,
    learning_rate=0.1,
    verbosity=-1,
    random_state=42,
    n_jobs=1,
)

# Old evaluation API
old_model = lgb.LGBMClassifier(**params)
old_model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    eval_names=["validation"],
)

# New evaluation API
new_model = lgb.LGBMClassifier(**params)
new_model.fit(
    X_train,
    y_train,
    eval_X=X_val,
    eval_y=y_val,
    eval_names=["validation"],
)

print("\nOld API evaluation results:")
print(old_model.evals_result_)

print("\nNew API evaluation results:")
print(new_model.evals_result_)

print("\nPredictions identical:",
      np.array_equal(old_model.predict(X_val), new_model.predict(X_val)))

print("Evaluation results identical:",
      old_model.evals_result_ == new_model.evals_result_)
