import numpy as np
import pytest
from xgboost import XGBClassifier
import xgboost as xgb

from test_xgb_basics import make_data


# 1. NaN values are treated as missing: fit and predict work, one label per row.
def test_nan_in_features_fit_and_predict_work():
    X, y = make_data(n_classes=2)
    X[::7, 1] = np.nan
    model = XGBClassifier(n_estimators=10, random_state=0)
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (X.shape[0],)


# 2. All training labels are 0: fit works and predicts class 0.

# I predicted an error, but XGBoost allows it.
# The proba problem is tested separately (xfail).
def test_single_class_label_zero_fit_works():
    X, _ = make_data(n_classes=2)
    y = np.zeros(X.shape[0], dtype=int)

    model = XGBClassifier(n_estimators=10, random_state=0)
    model.fit(X, y)

    preds = model.predict(X)
    assert np.all(preds == 0)



# 3. Labels are 1 and 2 (not starting at 0): fit raises an error.
def test_labels_not_starting_at_zero_fit_raises():
    X, y = make_data(n_classes=2)
    y = y + 1
    model = XGBClassifier(n_estimators=10, random_state=0)
    with pytest.raises(ValueError, match="Invalid classes"):
        model.fit(X, y)


# 4a. Train on 1 row with label 0: fit works and predict returns 1 label.
def test_single_row_label_zero_fit_and_predict_work():
    X, _ = make_data(n_classes=2)
    X1, y1 = X[:1], np.array([0])
    model = XGBClassifier(n_estimators=10, random_state=0)
    model.fit(X1, y1)
    preds = model.predict(X1)
    assert preds.shape == (1,)



# 4b. Train on 1 row with label 1: fit raises an error.
def test_single_row_label_one_fit_raises():
    X, _ = make_data(n_classes=2)
    X1, y1 = X[:1], np.array([1])
    model = XGBClassifier(n_estimators=10, random_state=0)

    # I predicted it would work. Labels must be 0..n-1, same rule as case 3.
    with pytest.raises(ValueError, match="Invalid classes"):
        model.fit(X1, y1)



# 5. Train on 4 columns, predict on 3: raises an error.
def test_predict_with_fewer_columns_raises():
    X, y = make_data(n_classes=2)
    model = XGBClassifier(n_estimators=10, random_state=0)
    model.fit(X, y)
    with pytest.raises(ValueError, match="Feature shape mismatch"):
        model.predict(X[:, :3])


# 6. X contains np.inf: fit raises an error.
def test_inf_in_features_fit_raises():
    X, y = make_data(n_classes=2)
    X[0, 0] = np.inf
    model = XGBClassifier(n_estimators=10, random_state=0)
    with pytest.raises(xgb.core.XGBoostError):
        model.fit(X, y)


@pytest.mark.xfail(
    strict=True,
    reason="xgboost 3.4.1: predict_proba has 2 columns when classes_ == [0]"
)
def test_single_class_proba_matches_classes():
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([0, 0, 0, 0])

    model = XGBClassifier()
    model.fit(X, y)
    proba = model.predict_proba(X)

    assert proba.shape[1] == len(model.classes_)
