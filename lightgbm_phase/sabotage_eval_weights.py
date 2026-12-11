
import numpy as np
import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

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

# Uneven weights: first half counts three times as much.
weights = np.ones(len(y_val))
weights[:len(weights) // 2] = 3.0

params = dict(
    n_estimators=30,
    learning_rate=0.1,
    verbosity=-1,
    random_state=42,
    n_jobs=1,
)

# Old API receives the weights.
old_model = lgb.LGBMClassifier(**params)
old_model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    eval_sample_weight=[weights],
)

# Deliberate sabotage: new API does NOT receive the weights.
new_model = lgb.LGBMClassifier(**params)
new_model.fit(
    X_train,
    y_train,
    eval_X=X_val,
    eval_y=y_val,
)

old_loss = old_model.evals_result_["valid_0"]["binary_logloss"][-1]
new_loss = new_model.evals_result_["valid_0"]["binary_logloss"][-1]

print("Old API weighted log loss:", old_loss)
print("New API unweighted log loss:", new_loss)
print("Log losses differ:", not np.isclose(old_loss, new_loss))
print(
    "Predictions identical:",
    np.array_equal(old_model.predict(X_val), new_model.predict(X_val)),
)
    