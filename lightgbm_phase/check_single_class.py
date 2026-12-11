
import numpy as np
from lightgbm import LGBMClassifier

X = np.arange(60).reshape(-1, 1)

for label in [0, 1]:
    print(f"\nTesting all labels = {label}")

    y = np.full(60, label, dtype=int)

    model = LGBMClassifier(
        n_estimators=10,
        verbose=-1,
        random_state=42
    )
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    print("Classes:", model.classes_)
    print("Probability shape:", probabilities.shape)
    print("First 5 probability rows:")
    print(probabilities[:5])
    print("First 2 rows:", probabilities[:2])
