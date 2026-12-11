
import xgboost as xgb
import pandas as pd
from sklearn.datasets import load_breast_cancer

print("XGBoost version:", xgb.__version__)

# Load the same dataset as our previous reproduction
dataset = load_breast_cancer()
X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
y = dataset.target

# Convert features to indicator (0/1) features
X = X > X.quantile(axis=0)

# Train the model
model = xgb.XGBClassifier(
    n_estimators=5,
    max_depth=3,
    random_state=42
)
model.fit(X, y)

booster = model.get_booster()

print("\nFeature types:", set(booster.feature_types or []))

# Inspect the text, JSON and DOT representations
for i, tree in enumerate(booster.get_dump(dump_format="text")):
    print(f"\n=== TEXT TREE {i} ===")
    print(tree)

for i, tree in enumerate(booster.get_dump(dump_format="json")):
    print(f"\n=== JSON TREE {i} ===")
    print(tree)

for i, tree in enumerate(booster.get_dump(dump_format="dot")):
    print(f"\n=== DOT TREE {i} ===")
    print(tree)
