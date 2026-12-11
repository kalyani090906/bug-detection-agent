
import xgboost as xgb
import pandas as pd
from sklearn.datasets import load_breast_cancer

print("XGBoost version:", xgb.__version__)

# Load a small example dataset
dataset = load_breast_cancer()
X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
y = dataset.target

# Convert every feature into a boolean feature
X = X > X.quantile(axis=0)

# Train a classifier
model = xgb.XGBClassifier(
    n_estimators=5,
    max_depth=3,
    random_state=42
)
model.fit(X, y)

# Inspect the booster
booster = model.get_booster()
print("Feature types:", set(booster.feature_types or []))

# Try converting the trees into a DataFrame
try:
    df = booster.trees_to_dataframe()
    print("\nSUCCESS: trees_to_dataframe() worked!")
    print(df.head())
    print("\nNumber of rows:", len(df))
except Exception as e:
    print("\nFAILED:", type(e).__name__, str(e))
