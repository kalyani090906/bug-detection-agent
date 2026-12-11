
import numpy as np
from lightgbm import LGBMClassifier

X = np.array([
    [0.0],
    [1.0],
    [np.inf],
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

predictions = model.predict(X)
probabilities = model.predict_proba(X)

print("Model fitted successfully.")
print("Predictions:", predictions)
print("Probability shape:", probabilities.shape)
print("Probabilities:")
print(probabilities)
print("All probabilities finite:", np.isfinite(probabilities).all())
print("All row sums equal 1:", np.allclose(probabilities.sum(axis=1), 1.0))
