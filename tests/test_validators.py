import pytest

from valencity.pii import PIIDetector, PIIMasker, PIIType
from valencity.pii.masker import MaskingConfig, MaskingStrategy, keyed_hash
from valencity.pii.validators import (
    credit_card_valid,
    iban_valid,
    luhn_valid,
    npi_valid,
    register_validator,
    ssn_valid,
)


@pytest.mark.parametrize("num", ["4111 1111 1111 1111", "5500-0000-0000-0004", "378282246310005"])
def test_real_card_numbers_pass(num):
    assert credit_card_valid(num)


@pytest.mark.parametrize("num", ["4111 1111 1111 1112", "0000 0000 0000 0000", "1234"])
def test_fake_card_numbers_fail(num):
    assert not credit_card_valid(num)


def test_luhn_basics():
    assert luhn_valid("79927398713")
    assert not luhn_valid("79927398710")
    assert not luhn_valid("")


@pytest.mark.parametrize(
    "iban",
    ["GB82 WEST 1234 5698 7654 32", "DE89370400440532013000", "JO94CBJO0010000000000131000302"],
)
def test_real_ibans_pass(iban):
    assert iban_valid(iban)


@pytest.mark.parametrize(
    "iban",
    ["GB83 WEST 1234 5698 7654 32", "DE8937040044053201300", "XX12"],
)
def test_bad_ibans_fail(iban):
    assert not iban_valid(iban)


def test_ssn_rules():
    assert ssn_valid("219-09-9998")
    for bad in ["000-12-3456", "666-12-3456", "912-12-3456", "123-00-4567", "123-45-0000", "078-05-1120"]:
        assert not ssn_valid(bad)


def test_npi_checksum():
    assert npi_valid("1234567893")
    assert not npi_valid("1234567890")


def test_detector_drops_invalid_cards_and_keeps_valid():
    d = PIIDetector(pii_types=[PIIType.CREDIT_CARD])
    assert d.scan_text("card 4111 1111 1111 1111")
    assert not d.scan_text("ref 4111 1111 1111 1112")


def test_detector_can_skip_validation():
    d = PIIDetector(pii_types=[PIIType.CREDIT_CARD], validate=False)
    assert d.scan_text("ref 4111 1111 1111 1112")


def test_numbers_inside_ids_are_not_phones():
    assert not PIIDetector(pii_types=[PIIType.PHONE]).scan_text("Invoice INV-2026-694923 attached")


def test_overlapping_matches_collapse_to_one():
    matches = PIIDetector().scan_text("pay 4111 1111 1111 1111 now")
    assert [m.pii_type for m in matches] == [PIIType.CREDIT_CARD]


def test_spaced_iban_is_found():
    found = PIIDetector(pii_types=[PIIType.IBAN]).scan_text("IBAN: JO94 CBJO 0010 0000 0000 0131 0003 02")
    assert found and found[0].value.replace(" ", "") == "JO94CBJO0010000000000131000302"


def test_custom_validator_is_used():
    register_validator("order_id", lambda v: v.endswith("7"))
    from valencity.pii.validators import is_valid

    assert is_valid("order_id", "A17")
    assert not is_valid("order_id", "A18")


def test_hmac_hash_depends_on_key():
    a = keyed_hash("jane@acme.com", "k" * 32)
    assert a == keyed_hash("jane@acme.com", "k" * 32)
    assert a != keyed_hash("jane@acme.com", "z" * 32)
    import hashlib

    assert a != hashlib.sha256(b"jane@acme.com").hexdigest()[:8]


def test_masker_hash_uses_env_key(monkeypatch):
    monkeypatch.setenv("VALENCITY_HASH_KEY", "e" * 32)
    m = PIIMasker(strategy=MaskingStrategy.HASH)
    assert m.mask_text("x@y.io") == m.mask_text("x@y.io") == f"[{keyed_hash('x@y.io', 'e' * 32).upper()}]"


def test_masker_hash_config_key_wins(monkeypatch):
    monkeypatch.setenv("VALENCITY_HASH_KEY", "e" * 32)
    cfg = MaskingConfig(strategy=MaskingStrategy.HASH, hash_key="c" * 32)
    assert PIIMasker(config=cfg).mask_text("x@y.io") == f"[{keyed_hash('x@y.io', 'c' * 32).upper()}]"
