import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def pii_df():
    return pd.DataFrame(
        {
            "email": ["john@example.com", "ana@test.org", "x@y.io"],
            "phone": ["+1 555-123-4567", "555 987 6543", "(555) 222-3333"],
            "age": [30, 40, 50],
            "note": ["hi", "there", "ok"],
        }
    )


@pytest.fixture
def numeric_df():
    return pd.DataFrame(
        {
            "a": np.random.default_rng(0).normal(0, 1, 500),
            "b": np.random.default_rng(1).normal(0, 1, 500),
        }
    )


@pytest.fixture
def xy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("xyz"))
    y = pd.Series((X.x > 0).astype(int))
    return X, y
