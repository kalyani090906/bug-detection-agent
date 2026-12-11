
"""
Basic behavior tests for LightGBM's LGBMClassifier.

Reference:
https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html

Tests:
1. predict() returns one label per input row.
2. Binary predict_proba() has two columns and rows sum to 1.
3. Multiclass predict_proba() has one column per class.
"""

import numpy as np
from lightgbm import LGBMClassifier


def test_predict_returns_one_label_per_row():
    X = np.array([[0], [1], [2], [3], [4], [5]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(X)
    assert set(predictions).issubset(set(y))


def test_binary_predict_proba_shape_and_sum():
    X = np.array([[0], [1], [2], [3], [4], [5]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_multiclass_predict_proba_shape():
    X = np.array([[0], [1], [2], [3], [4], [5], [6], [7], [8]])
    y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])

    model = LGBMClassifier(
        n_estimators=10,
        verbose=-1,
        random_state=42
    )
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
