
import numpy as np
import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

print("LightGBM version:", lgb.__version__)

X, y0 = make_classification(
    n_samples=240,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    random_state=42,
)

# Change labels from 0/1 to 1/2.
y = y0 + 1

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

# Unequal class weights keyed by the original labels.
class_weights = {1: 1.0, 2: 4.0}

def run_test(name, use_old_api):
    model = lgb.LGBMClassifier(**params)
    try:
        if use_old_api:
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_class_weight=[class_weights],
            )
        else:
            model.fit(
                X_train,
                y_train,
                eval_X=X_val,
                eval_y=y_val,
                eval_class_weight=[class_weights],
            )

        results = model.evals_result_
        print(f"\n{name}: SUCCESS")
        print("Classes:", model.classes_)
        print("Final log loss:",
              results["valid_0"]["binary_logloss"][-1])
        print("Predicted labels:", np.unique(model.predict(X_val)))
        return model, results

    except Exception as exc:
        print(f"\n{name}: ERROR")
        print(type(exc).__name__ + ":", exc)
        return None, None

old_model, old_results = run_test("Old API", True)
new_model, new_results = run_test("New API", False)

if old_results is not None and new_results is not None:
    print("\nEvaluation results identical:", old_results == new_results)
    print(
        "Predictions identical:",
        np.array_equal(old_model.predict(X_val), new_model.predict(X_val)),
    )
