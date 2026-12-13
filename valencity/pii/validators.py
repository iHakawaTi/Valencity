"""Deterministic checks that confirm a regex match is real PII.

Regexes find things that *look* like a card number or an IBAN. Many
order IDs, invoice numbers and timestamps look the same. The checks
here use the checksums and rules that real identifiers must satisfy,
so a match that fails them is dropped instead of being reported.

Every validator takes the matched string and returns ``True`` when the
value passes. They never raise.
"""

import re
from typing import Callable, Dict, Optional, Union

from valencity.pii.patterns import PIIType

Validator = Callable[[str], bool]

_NON_DIGITS = re.compile(r"\D")
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]")


def _digits(value: str) -> str:
    return _NON_DIGITS.sub("", value)


def luhn_valid(number: str) -> bool:
    """Return True when the digits of ``number`` pass the Luhn checksum."""
    digits = _digits(number)
    if not digits:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def credit_card_valid(value: str) -> bool:
    """Card numbers are 13 to 19 digits, not all the same, and pass Luhn."""
    digits = _digits(value)
    if not 13 <= len(digits) <= 19:
        return False
    if len(set(digits)) == 1:
        return False
    return luhn_valid(digits)


# Lengths from the SWIFT IBAN registry for common countries. Countries not
# listed are still accepted when the length is in the legal 15 to 34 range.
IBAN_LENGTHS: Dict[str, int] = {
    "AE": 23, "AT": 20, "BE": 16, "BH": 22, "CH": 21, "CY": 28, "CZ": 24,
    "DE": 22, "DK": 18, "EE": 20, "EG": 29, "ES": 24, "FI": 18, "FR": 27,
    "GB": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23,
    "IT": 27, "JO": 30, "KW": 30, "LB": 28, "LU": 20, "MT": 31, "NL": 18,
    "NO": 15, "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "SA": 24,
    "SE": 24, "SI": 19, "SK": 24, "TR": 26, "TN": 24,
}


def iban_valid(value: str) -> bool:
    """Check an IBAN's length for its country and its ISO 7064 mod-97 digits."""
    iban = _NON_ALNUM.sub("", value).upper()
    if not 15 <= len(iban) <= 34:
        return False
    if not (iban[:2].isalpha() and iban[2:4].isdigit()):
        return False
    expected = IBAN_LENGTHS.get(iban[:2])
    if expected is not None and len(iban) != expected:
        return False
    rearranged = iban[4:] + iban[:4]
    try:
        numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    except ValueError:
        return False
    return int(numeric) % 97 == 1


def ssn_valid(value: str) -> bool:
    """US SSN rules: 9 digits, no 000/666/9xx area, no 00 group, no 0000 serial."""
    digits = _digits(value)
    if len(digits) != 9:
        return False
    area, group, serial = digits[:3], digits[3:5], digits[5:]
    if area in ("000", "666") or area[0] == "9":
        return False
    if group == "00" or serial == "0000":
        return False
    # Numbers the SSA has said are never issued (used in old adverts/samples).
    if digits in ("078051120", "219099999", "123456789"):
        return False
    return len(set(digits)) > 1


def npi_valid(value: str) -> bool:
    """US NPI: 10 digits whose Luhn check uses the 80840 health-industry prefix."""
    digits = _digits(value)
    if len(digits) != 10 or digits[0] not in "12":
        return False
    return luhn_valid("80840" + digits)


def phone_valid(value: str) -> bool:
    """Phone numbers have 7 to 15 digits (ITU E.164) and are not one repeated digit."""
    digits = _digits(value)
    if not 7 <= len(digits) <= 15:
        return False
    return len(set(digits)) > 1


def ip_valid(value: str) -> bool:
    """Reject version-like strings such as 1.0.0.0 and the 0.0.0.0 address."""
    parts = value.split(".")
    if len(parts) != 4:
        return False
    if value == "0.0.0.0":
        return False
    # Leading zeros ("01.02.03.04") are almost always versions or IDs.
    return all(p == "0" or not p.startswith("0") for p in parts)


DEFAULT_VALIDATORS: Dict[PIIType, Validator] = {
    PIIType.CREDIT_CARD: credit_card_valid,
    PIIType.IBAN: iban_valid,
    PIIType.SSN: ssn_valid,
    PIIType.MEDICAL_LICENSE: npi_valid,
    PIIType.PHONE: phone_valid,
    PIIType.IP_ADDRESS: ip_valid,
}

_custom_validators: Dict[str, Validator] = {}


def register_validator(pii_type: Union[PIIType, str], func: Validator) -> None:
    """Attach a validator to a built-in type or to a custom pattern name."""
    key = pii_type.value if isinstance(pii_type, PIIType) else pii_type
    _custom_validators[key] = func


def get_validator(pii_type: Union[PIIType, str]) -> Optional[Validator]:
    """Return the validator for a type, or None when the type has no check."""
    key = pii_type.value if isinstance(pii_type, PIIType) else pii_type
    if key in _custom_validators:
        return _custom_validators[key]
    if isinstance(pii_type, PIIType):
        return DEFAULT_VALIDATORS.get(pii_type)
    try:
        return DEFAULT_VALIDATORS.get(PIIType(pii_type))
    except ValueError:
        return None


def is_valid(pii_type: Union[PIIType, str], value: str) -> bool:
    """Run the validator for ``pii_type``; types without one always pass."""
    validator = get_validator(pii_type)
    if validator is None:
        return True
    try:
        return bool(validator(value))
    except Exception:  # a broken custom validator must not crash a scan
        return False


__all__ = [
    "luhn_valid",
    "credit_card_valid",
    "iban_valid",
    "ssn_valid",
    "npi_valid",
    "phone_valid",
    "ip_valid",
    "register_validator",
    "get_validator",
    "is_valid",
    "DEFAULT_VALIDATORS",
    "IBAN_LENGTHS",
]
