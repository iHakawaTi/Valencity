import pandas as pd
import pytest

from valencity.pii import PIIDetector, PIIMasker


def test_scan_finds_email_and_phone(pii_df):
    report = PIIDetector().scan_dataframe(pii_df)
    assert report.has_pii
    assert {"email", "phone"} <= set(report.columns_with_pii)
    assert "age" not in report.columns_with_pii


def test_scan_text_finds_email():
    assert PIIDetector().scan_text("mail me at john@example.com")


@pytest.mark.parametrize("strategy", ["redact", "hash", "partial", "fake"])
def test_mask_changes_every_email(pii_df, strategy):
    masked = PIIMasker(strategy=strategy).mask_dataframe(pii_df)
    for before, after in zip(pii_df["email"], masked["email"]):
        assert before != after
    # non-PII columns are left alone
    assert masked["age"].tolist() == pii_df["age"].tolist()


def test_mask_works_on_explicit_string_dtype(pii_df):
    # pandas string dtype (default for text in pandas 3) must still be masked
    df = pii_df.astype({"email": "string"})
    masked = PIIMasker(strategy="redact").mask_dataframe(df)
    assert all("@" not in v for v in masked["email"])


def test_mask_does_not_modify_input_by_default(pii_df):
    original = pii_df.copy()
    PIIMasker(strategy="redact").mask_dataframe(pii_df)
    pd.testing.assert_frame_equal(pii_df, original)
