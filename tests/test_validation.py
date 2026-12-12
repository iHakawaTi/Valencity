import pytest

from valencity.validation import (
    DataProfiler,
    DataQualityChecker,
    DataSchema,
    DriftDetector,
    expect,
)


def test_schema_accepts_matching_data(numeric_df):
    assert DataSchema.from_dataframe(numeric_df).validate(numeric_df).is_valid


def test_schema_rejects_missing_column(numeric_df):
    result = DataSchema.from_dataframe(numeric_df).validate(numeric_df.drop(columns="b"))
    assert not result.is_valid
    assert result.errors


def test_quality_report_counts_rows(numeric_df):
    import pandas as pd

    data = pd.concat([numeric_df, numeric_df.head(5)])
    report = DataQualityChecker().full_report(data)
    assert report.total_rows == len(data)


def test_profiler_shape(numeric_df):
    profile = DataProfiler().profile(numeric_df)
    assert (profile.total_rows, profile.total_columns) == (500, 2)


@pytest.mark.parametrize("method", ["ks_test", "psi", "jensen_shannon"])
def test_drift_detects_shift_but_not_shuffle(numeric_df, method):
    detector = DriftDetector(method=method)
    detector.fit(reference_df=numeric_df)
    assert not detector.detect(current_df=numeric_df.sample(frac=1, random_state=2)).has_drift
    shifted = detector.detect(current_df=numeric_df + 3)
    assert shifted.has_drift
    assert set(shifted.drifted_columns) == {"a", "b"}


@pytest.mark.parametrize("bad", ["chi2", "js"])
def test_drift_rejects_unknown_method_names(numeric_df, bad):
    with pytest.raises(ValueError):
        DriftDetector(method=bad).fit(reference_df=numeric_df)
        DriftDetector(method=bad).detect(current_df=numeric_df)


def test_expect_pass_and_fail(numeric_df):
    assert expect(numeric_df).column("a").to_not_be_null().run().passed
    assert not expect(numeric_df).column("a").to_be_between(0, 1).run().passed


def test_drift_handles_text_columns():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 300), "city": rng.choice(["A", "B"], 300)})
    cur = pd.DataFrame({"x": rng.normal(0, 1, 300), "city": rng.choice(["A", "B", "C"], 300, p=[0.1, 0.1, 0.8])})
    detector = DriftDetector(method="ks_test")
    detector.fit(reference_df=ref)
    report = detector.detect(current_df=cur)
    assert "city" in report.drifted_columns
    assert "x" not in report.drifted_columns


def test_schema_treats_text_as_string():
    import pandas as pd

    df = pd.DataFrame({"name": ["a", "bb"]})
    assert DataSchema.from_dataframe(df).validate(df).is_valid
