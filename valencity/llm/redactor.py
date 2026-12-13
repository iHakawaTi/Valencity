"""Keep PII out of prompts, chat history and RAG documents sent to an LLM."""

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Sequence, Union

from valencity.llm.vault import PlaceholderVault, _label
from valencity.pii.detector import PIIDetector, PIIMatch
from valencity.pii.patterns import PIIPatterns, PIIType
from valencity.utils.logging import get_logger

logger = get_logger(__name__)

# Dates and ICD-10-like codes ("A12") are everywhere in normal prompts and
# hiding them hurts the answer more than it protects anyone. Pass pii_types
# to LLMRedactor to include them.
DEFAULT_SKIP = {PIIType.DATE_OF_BIRTH, PIIType.MEDICAL_CODE}

ON_LEAK_CHOICES = ("redact", "block", "allow")
DOC_TEXT_KEYS = ("page_content", "text", "content")


class PIILeakError(RuntimeError):
    """Raised when a model response contains PII and the policy is 'block'."""

    def __init__(self, matches: List[PIIMatch]):
        self.matches = matches
        kinds = sorted({_label(m.pii_type) for m in matches})
        super().__init__(
            f"The model response contains personal data ({', '.join(kinds)}) "
            "that was not in the redacted prompt."
        )


@dataclass
class GuardResult:
    """Outcome of checking a model response for leaked PII."""

    text: str
    leaks: List[PIIMatch] = field(default_factory=list)

    @property
    def leaked(self) -> bool:
        return bool(self.leaks)


class LLMRedactor:
    """Swap PII for placeholders before a model call, and back afterwards.

    Example:
        >>> r = LLMRedactor()
        >>> safe = r.redact("Email jane@acme.com about invoice 7")
        >>> safe
        'Email [EMAIL_1] about invoice 7'
        >>> answer = call_your_llm(safe)        # the model never sees the email
        >>> r.restore(answer)                   # "[EMAIL_1]" -> "jane@acme.com"

    Use one redactor per conversation or request: its vault holds the real
    values, and every placeholder it issued can be restored.
    """

    def __init__(
        self,
        pii_types: Optional[Sequence[Union[PIIType, str]]] = None,
        detector: Optional[PIIDetector] = None,
        vault: Optional[PlaceholderVault] = None,
        use_nlp: bool = False,
    ):
        if detector is None:
            if pii_types is None:
                pii_types = [
                    t for t in PIIPatterns.get_all_patterns() if t not in DEFAULT_SKIP
                ]
                if use_nlp:
                    pii_types += [PIIType.NAME, PIIType.ADDRESS]
            detector = PIIDetector(pii_types=list(pii_types), use_nlp=use_nlp)
        self.detector = detector
        self.vault = vault if vault is not None else PlaceholderVault()

    def fork(self) -> "LLMRedactor":
        """A redactor with the same detector and an empty vault."""
        return LLMRedactor(detector=self.detector)

    # ------------------------------------------------------------------ text

    def find(self, text: str) -> List[PIIMatch]:
        """PII in ``text``, ignoring placeholders this redactor already issued."""
        if not isinstance(text, str) or not text:
            return []
        return [m for m in self.detector.scan_text(text) if not self.vault.is_placeholder(m.value)]

    def redact(self, text: str) -> str:
        """Replace each piece of PII with a placeholder such as ``[PHONE_2]``."""
        matches = self.find(text)
        if not matches:
            return text
        out = text
        for m in sorted(matches, key=lambda m: m.start, reverse=True):
            out = out[: m.start] + self.vault.token_for(m.value, m.pii_type) + out[m.end :]
        return out

    def restore(self, text: str) -> str:
        """Put the real values back in place of the placeholders."""
        if not isinstance(text, str):
            return text
        return self.vault.restore(text)

    # -------------------------------------------------------------- messages

    def redact_messages(self, messages: Iterable[Any]) -> List[Any]:
        """Redact a chat history in the OpenAI / Groq / Anthropic message shape.

        Each message is a dict with a ``content`` that is a string or a list of
        parts (``{"type": "text", "text": ...}``). Other parts, such as
        images, are passed through. The input is not modified.
        """
        out = []
        for msg in messages:
            if not isinstance(msg, dict):
                out.append(msg)
                continue
            new = dict(msg)
            if "content" in new:
                new["content"] = self._redact_content(new["content"])
            out.append(new)
        return out

    def _redact_content(self, content: Any) -> Any:
        if isinstance(content, str):
            return self.redact(content)
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    part = {**part, "text": self.redact(part["text"])}
                elif isinstance(part, str):
                    part = self.redact(part)
                parts.append(part)
            return parts
        return content

    # ------------------------------------------------------------- documents

    def redact_documents(
        self, documents: Iterable[Any], text_keys: Sequence[str] = DOC_TEXT_KEYS
    ) -> List[Any]:
        """Redact RAG documents before they are embedded or put in a prompt.

        Accepts plain strings, dicts with one of ``text_keys`` (``page_content``,
        ``text``, ``content``) and objects with a ``page_content`` attribute
        such as LangChain or LlamaIndex documents. Copies are returned; the
        originals are not changed. Metadata is left as it is.
        """
        out = []
        for doc in documents:
            if isinstance(doc, str):
                out.append(self.redact(doc))
            elif isinstance(doc, dict):
                new = dict(doc)
                for key in text_keys:
                    if isinstance(new.get(key), str):
                        new[key] = self.redact(new[key])
                        break
                out.append(new)
            elif isinstance(getattr(doc, "page_content", None), str):
                new = copy.copy(doc)
                try:
                    new.page_content = self.redact(doc.page_content)
                except AttributeError:  # frozen objects
                    logger.warning("Could not redact a read-only document; skipped it.")
                    new = doc
                out.append(new)
            else:
                out.append(doc)
        return out

    # ---------------------------------------------------------------- output

    def check_output(self, text: str, on_leak: str = "redact") -> GuardResult:
        """Look for PII in a model response before anything is restored.

        The model only ever saw placeholders, so real PII in its answer came
        from somewhere else: the system prompt, a tool result, its training
        data, or a hallucination. ``on_leak`` decides what happens:

        - ``"redact"``: replace it with ``[REDACTED_<TYPE>]``
        - ``"block"``: raise :class:`PIILeakError`
        - ``"allow"``: leave it, but report it in ``GuardResult.leaks``
        """
        if on_leak not in ON_LEAK_CHOICES:
            raise ValueError(f"on_leak must be one of {ON_LEAK_CHOICES}, got {on_leak!r}")
        leaks = self.find(text)
        if not leaks:
            return GuardResult(text=text)
        logger.warning(
            "Model response contains %d piece(s) of PII: %s",
            len(leaks),
            ", ".join(sorted({_label(m.pii_type) for m in leaks})),
        )
        if on_leak == "block":
            raise PIILeakError(leaks)
        if on_leak == "allow":
            return GuardResult(text=text, leaks=leaks)
        out = text
        for m in sorted(leaks, key=lambda m: m.start, reverse=True):
            out = out[: m.start] + f"[REDACTED_{_label(m.pii_type)}]" + out[m.end :]
        return GuardResult(text=out, leaks=leaks)

    def finish(self, text: str, on_leak: str = "redact", restore: bool = True) -> str:
        """``check_output`` then ``restore``: what to show the user."""
        checked = self.check_output(text, on_leak=on_leak).text
        return self.restore(checked) if restore else checked


def redact_for_llm(
    text: str, pii_types: Optional[Sequence[Union[PIIType, str]]] = None
) -> "tuple[str, LLMRedactor]":
    """One-liner: ``safe, r = redact_for_llm(prompt)``; later ``r.restore(answer)``."""
    r = LLMRedactor(pii_types=pii_types)
    return r.redact(text), r


__all__ = [
    "LLMRedactor",
    "GuardResult",
    "PIILeakError",
    "redact_for_llm",
    "DEFAULT_SKIP",
]
