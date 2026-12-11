
import numpy as np
from fix_single_class import FixedXGBClassifier


def test_single_class():
    X = np.arange(60).reshape(-1, 1)
    y = np.zeros(60, dtype=int)

    model = FixedXGBClassifier(n_estimators=2)
    model.fit(X, y)

    proba = model.predict_proba(X)

    assert model.classes_.tolist() == [0]
    assert proba.shape == (60, 1)
    assert np.allclose(proba, 1.0)


def test_two_classes():
    X = np.arange(60).reshape(-1, 1)
    y = np.array([0, 1] * 30)

    model = FixedXGBClassifier(n_estimators=2)
    model.fit(X, y)

    proba = model.predict_proba(X)

    assert proba.shape == (60, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_three_classes():
    X = np.arange(60).reshape(-1, 1)
    y = np.array([0, 1, 2] * 20)

    model = FixedXGBClassifier(n_estimators=2)
    model.fit(X, y)

    proba = model.predict_proba(X)

    assert proba.shape == (60, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
