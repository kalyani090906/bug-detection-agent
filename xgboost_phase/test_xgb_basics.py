import numpy as np
from xgboost import XGBClassifier


def make_data(n_classes, n_rows=60, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_features))
    y = np.arange(n_rows) % n_classes
    rng.shuffle(y)
    return X, y


# Docs: Python API Reference -> XGBClassifier.predict (returns predicted class labels)
def test_predict_returns_valid_labels():
    X, y = make_data(n_classes=2)
    model = XGBClassifier(n_estimators=10, random_state=0)
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (X.shape[0],)
    assert set(np.unique(preds)).issubset(set(np.unique(y)))


# Docs: Python API Reference -> XGBClassifier.predict_proba (returns class probabilities, shape [n_samples, n_classes])
def test_predict_proba_binary_shape_and_sums_to_one():
    X, y = make_data(n_classes=2)
    model = XGBClassifier(n_estimators=10, random_state=0)
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


# Docs: Python API Reference -> XGBClassifier.predict_proba with multi-class objective (multi:softprob)
def test_predict_proba_multiclass_shape():
    X, y = make_data(n_classes=3)
    model = XGBClassifier(n_estimators=10, random_state=0)
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (X.shape[0], 3)
