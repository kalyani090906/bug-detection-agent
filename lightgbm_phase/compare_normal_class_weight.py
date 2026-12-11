
import numpy as np
import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=240,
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

class_weights = {0: 1.0, 1: 4.0}

for name, use_old_api in [("Old API", True), ("New API", False)]:
    model = lgb.LGBMClassifier(**params)

    try:
        if use_old_api:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_class_weight=[class_weights],
            )
        else:
            model.fit(
                X_train, y_train,
                eval_X=X_val,
                eval_y=y_val,
                eval_class_weight=[class_weights],
            )

        print(f"{name}: SUCCESS")
        print(
            "Final log loss:",
            model.evals_result_["valid_0"]["binary_logloss"][-1],
        )
    except Exception as exc:
        print(f"{name}: ERROR — {type(exc).__name__}: {exc}")
