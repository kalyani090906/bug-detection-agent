
import xgboost as xgb
import numpy as np

print("XGBoost version:", xgb.__version__)

# Exact small training dataset from the original issue
X_train = np.array([
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1],
], dtype=np.float32)

y_train = np.array([1, 1, 1, 0, 0, 0, 0])

feature_names = [
    "monday", "tuesday", "wednesday", "thursday", "friday"
]

dtrain = xgb.DMatrix(
    X_train,
    label=y_train,
    feature_names=feature_names,
    feature_types=["i"] * 5,
)

params = {
    "eta": 1,
    "objective": "reg:squarederror",
    "lambda": 0.0,
    "base_score": 0.0,
    "nthread": 1,
    "max_depth": 1,
}

model = xgb.train(params, dtrain, num_boost_round=1)


print("\n=== MAPPED TEXT DUMP ===")
print(model.get_dump(fmap="mapping.txt")[0])

print("\n=== MAPPED DOT DUMP ===")
print(model.get_dump(fmap="mapping.txt", dump_format="dot")[0])


print("\n=== EXACT SPLIT CONDITION ===")
print("First text-dump line:", model.get_dump()[0].splitlines()[0])

for fmt in ["text", "json", "dot"]:
    print(f"\n=== {fmt.upper()} DUMP ===")
    print(model.get_dump(dump_format=fmt)[0])



print("\n=== PREDICTED LEAF NODES ===")

leaf_ids = model.predict(dtrain, pred_leaf=True)
print("Leaf IDs:", leaf_ids)

print("\n=== CHECK MONDAY FEATURE ===")

for i, row in enumerate(X_train):
    if row[0] == 1:
        print(
            f"Row {i}: monday=1, "
            f"actual label={y_train[i]}, "
            f"leaf reached={leaf_ids[i]}"
        )

print("\n=== PREDICTIONS BY MONDAY VALUE ===")

predictions = model.predict(dtrain)

for i, row in enumerate(X_train):
    print(
        f"Row {i}: monday={row[0]:.0f}, "
        f"actual={y_train[i]}, "
        f"prediction={predictions[i]:.4f}, "
        f"leaf={leaf_ids[i]:.0f}"
    )