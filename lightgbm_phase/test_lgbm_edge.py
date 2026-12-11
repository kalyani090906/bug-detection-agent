
import numpy as np
import pytest
from lightgbm import LGBMClassifier


def test_nan_features():
    X = np.array([
        [0.0], [1.0], [np.nan],
        [3.0], [4.0], [np.nan]
    ])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)
    assert len(predictions) == len(X)


def test_single_class_zero():
    X = np.arange(60).reshape(-1, 1)
    y = np.zeros(60, dtype=int)

    model = LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert model.classes_.tolist() == [0]
    assert probabilities.shape == (60, 1)
    assert np.allclose(probabilities, 1.0)


def test_single_class_one():
    X = np.arange(60).reshape(-1, 1)
    y = np.ones(60, dtype=int)

    model = LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert model.classes_.tolist() == [1]
    assert probabilities.shape == (60, 1)
    assert np.allclose(probabilities, 1.0)


def test_one_training_sample():
    X = np.array([[1.0]])
    y = np.array([0])

    model = LGBMClassifier(n_estimators=2, verbose=-1, random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)
    assert len(predictions) == 1


def test_predict_proba_with_three_classes():
    X = np.arange(90).reshape(-1, 1)
    y = np.array([0, 1, 2] * 30)

    model = LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (90, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_infinite_features():
    X = np.array([[0.0], [1.0], [np.inf], [3.0], [4.0], [5.0]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)

    with pytest.raises((ValueError, RuntimeError)):
        model.fit(X, y)
