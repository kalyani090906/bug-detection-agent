
import numpy as np
from lightgbm import LGBMClassifier

X = np.array([
    [0.0],
    [1.0],
    [2.0],  # Control: finite value instead of np.inf
    [3.0],
    [4.0],
    [5.0]
])

y = np.array([0, 0, 0, 1, 1, 1])

model = LGBMClassifier(
    n_estimators=10,
    verbose=-1,
    random_state=42
)

model.fit(X, y)

print("Predictions:", model.predict(X))
print("Probabilities:")
print(model.predict_proba(X))
