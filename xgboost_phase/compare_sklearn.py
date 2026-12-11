
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier

X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
y = np.array([0, 0, 0, 0])

model = DummyClassifier(strategy="prior")
model.fit(X, y)

proba = model.predict_proba(X)

print("scikit-learn version:", sklearn.__version__)
print("classes_:", model.classes_)
print("predict_proba shape:", proba.shape)
print("predict_proba values:\n", proba)
