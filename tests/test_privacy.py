from valencity.privacy import ComplianceChecker, DifferentialPrivacy


def test_laplace_adds_noise_near_value():
    values = [
        DifferentialPrivacy().laplace_mechanism(value=100.0, sensitivity=1.0, epsilon=1.0)
        for _ in range(200)
    ]
    assert len(set(values)) > 1
    assert 95 < sum(values) / len(values) < 105


def test_gdpr_flags_raw_pii(pii_df):
    result = ComplianceChecker().check_gdpr(pii_df)
    assert not result.satisfied
    assert result.violations
