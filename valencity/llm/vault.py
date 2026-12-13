"""Placeholder vault: swaps PII for stable tokens and swaps it back."""

import re
import threading
from typing import Dict, Iterator, Optional, Tuple, Union

from valencity.pii.patterns import PIIType

PLACEHOLDER_RE = re.compile(r"\[([A-Z][A-Z0-9_]*?)_(\d+)\]")


def _label(pii_type: Union[PIIType, str]) -> str:
    raw = pii_type.value if isinstance(pii_type, PIIType) else str(pii_type)
    label = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").upper()
    return label or "PII"


class PlaceholderVault:
    """Keeps the mapping between real values and placeholders like ``[EMAIL_1]``.

    The same value always gets the same placeholder within one vault, so a
    model can still tell that two mentions are the same person. The real
    values never leave this object; keep one vault per conversation or per
    request and drop it when the conversation ends.
    """

    def __init__(self) -> None:
        self._by_value: Dict[Tuple[str, str], str] = {}
        self._by_token: Dict[str, str] = {}
        self._counters: Dict[str, int] = {}
        self._lock = threading.Lock()

    def token_for(self, value: str, pii_type: Union[PIIType, str]) -> str:
        """Return the placeholder for ``value``, creating one the first time."""
        label = _label(pii_type)
        key = (label, value)
        with self._lock:
            token = self._by_value.get(key)
            if token is None:
                n = self._counters.get(label, 0) + 1
                self._counters[label] = n
                token = f"[{label}_{n}]"
                self._by_value[key] = token
                self._by_token[token] = value
            return token

    def value_for(self, token: str) -> Optional[str]:
        """Return the real value behind a placeholder, or None if unknown."""
        return self._by_token.get(token)

    def is_placeholder(self, text: str) -> bool:
        return text in self._by_token

    def restore(self, text: str) -> str:
        """Put the real values back wherever a known placeholder appears.

        Placeholders the vault never issued are left as they are.
        """
        if not text or "[" not in text:
            return text

        def swap(m: "re.Match[str]") -> str:
            return self._by_token.get(m.group(0), m.group(0))

        return PLACEHOLDER_RE.sub(swap, text)

    def items(self) -> Iterator[Tuple[str, str]]:
        """Yield (placeholder, real value) pairs. Handle with care."""
        return iter(list(self._by_token.items()))

    def clear(self) -> None:
        with self._lock:
            self._by_value.clear()
            self._by_token.clear()
            self._counters.clear()

    def __len__(self) -> int:
        return len(self._by_token)

    def __repr__(self) -> str:  # never print the real values
        return f"PlaceholderVault({len(self)} placeholders)"
