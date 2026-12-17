import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from ml.data import apply_label
from ml.model import compute_model_metrics, train_model


def test_apply_labels():
    """Verify that binary predictions return the correct income labels."""
    assert apply_label(np.array([0])) == "<=50K"
    assert apply_label(np.array([1])) == ">50K"


def test_train_model():
    """Verify that training returns a fitted Random Forest classifier."""
    X_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(X_train, y_train)

    assert isinstance(model, RandomForestClassifier)
    check_is_fitted(model)


def test_compute_model_metrics():
    """Verify precision, recall, and F1-score against known values."""
    y = np.array([1, 1, 1, 1, 0, 0])
    preds = np.array([1, 1, 0, 0, 1, 0])

    precision, recall, fbeta = compute_model_metrics(y, preds)

    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(1 / 2)
    assert fbeta == pytest.approx(4 / 7)
