import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from valencity.leakage import (
    LeakageDetector,
    SafeCrossValidator,
    safe_train_test_split,
    temporal_train_test_split,
)


def test_safe_cross_validator_scores(xy):
    X, y = xy
    scores = SafeCrossValidator(n_splits=5, preprocessor=StandardScaler()).cross_val_score(
        LogisticRegression(), X, y
    )
    assert len(scores) == 5
    assert min(scores) > 0.8


def test_target_leakage_flags_copied_target(xy):
    X, y = xy
    leaky = X.copy()
    leaky["leak"] = y
    warnings = LeakageDetector().check_target_leakage(leaky, y)
    assert any("leak" in w.source for w in warnings)


def test_target_leakage_quiet_on_clean_features(xy):
    X, y = xy
    assert not [w for w in LeakageDetector().check_target_leakage(X[["y", "z"]], y)]


def test_temporal_split_keeps_time_order(xy):
    X, y = xy
    X = X.copy()
    X["date"] = pd.date_range("2024-01-01", periods=len(X))
    X_train, X_test, *_ = temporal_train_test_split(X, y, time_column="date")
    assert len(X_train) + len(X_test) == len(X)
    assert X_train["date"].max() < X_test["date"].min()


def test_safe_split_sizes(xy):
    X, y = xy
    parts = safe_train_test_split(X, y)
    assert len(parts) == 4
    assert len(parts[0]) + len(parts[1]) == len(X)


def test_leakage_checks_skip_text_columns(xy):
    X, y = xy
    X = X.copy()
    X["label"] = ["a", "b"] * (len(X) // 2)
    LeakageDetector().check_target_leakage(X, y)
    LeakageDetector().check_feature_leakage(X.iloc[:150], X.iloc[150:])
