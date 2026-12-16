import pandas as pd
from sklearn.metrics import f1_score
from train import load_data, train_model


def test_data_shape():
    X_train, X_test, y_train, y_test = load_data()
    total_rows = len(X_train) + len(X_test)
    assert total_rows == 10000, f"Contains: {total_rows} rows"
    assert X_train.shape[1] == 5, f"Contains: {X_train.shape[1]} features"
    assert X_test.shape[1] == 5, f"Contains: {X_test.shape[1]} features"


def test_no_missing_values():
    X_train, X_test, y_train, y_test = load_data()
    assert not pd.DataFrame(X_train).isnull().any().any(), "X_train contains missing values"
    assert not pd.DataFrame(X_test).isnull().any().any(), "X_test contains missing values"
    assert not pd.DataFrame(y_train).isnull().any().any(), "y_train contains missing values"
    assert not pd.DataFrame(y_test).isnull().any().any(), "y_test contains missing values"


def test_predictions_format():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train.values.ravel())
    y_pred = model.predict(X_test)

    assert len(y_pred) == len(y_test), f"Expected {len(y_test)} predictions, got {len(y_pred)}"
    assert set(y_pred).issubset({0, 1}), f"Predictions contain invalid values: {set(y_pred)}"


def test_f1_score_threshold():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train.values.ravel())
    y_pred = model.predict(X_test)

    score = f1_score(y_test, y_pred)
    assert score >= 0.70, f"Current F1 score {score:.4f} but expected score >= 0.70"


test_data_shape()
test_no_missing_values()
test_predictions_format()
test_f1_score_threshold()
