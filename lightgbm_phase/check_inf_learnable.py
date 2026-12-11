
import numpy as np
from lightgbm import LGBMClassifier

# Create 200 rows with a clear relationship:
# class 1 when x > 0, otherwise class 0
X_train = np.arange(-100, 100, dtype=float).reshape(-1, 1)
y_train = (X_train[:, 0] > 0).astype(int)

model = LGBMClassifier(
    n_estimators=50,
    min_child_samples=5,
    learning_rate=0.1,
    verbose=-1,
    random_state=42
)

# First, train and test on ordinary finite values
model.fit(X_train, y_train)

baseline_predictions = model.predict(X_train)
baseline_accuracy = np.mean(baseline_predictions == y_train)

print("Baseline accuracy:", baseline_accuracy)

# Now test very large positive values, including infinity
X_test = np.array([
    [-50.0],
    [-1.0],
    [1.0],
    [50.0],
    [np.inf],
    [np.inf]
])

print("\nTest inputs:", X_test.ravel())
print("Predictions:", model.predict(X_test))
print("Probabilities:")
print(model.predict_proba(X_test))
