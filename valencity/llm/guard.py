"""Wrap any LLM call so PII is redacted on the way in and restored on the way out.

No SDK is imported here. ``guard`` works with any function, and
``protect_client`` works with clients that follow the OpenAI shape
(OpenAI, Groq, Together, Mistral, vLLM, Ollama's OpenAI endpoint) or the
Anthropic shape (``client.messages.create``).
"""

import functools
from typing import Any, Callable, Optional, TypeVar

from valencity.llm.redactor import ON_LEAK_CHOICES, LLMRedactor

F = TypeVar("F", bound=Callable[..., Any])

# Keyword arguments that carry user text into a model call.
TEXT_KWARGS = ("prompt", "input", "text", "system", "query", "question", "context")
MESSAGE_KWARGS = ("messages",)
DOC_KWARGS = ("documents", "docs")


def _redact_value(r: LLMRedactor, value: Any) -> Any:
    if isinstance(value, str):
        return r.redact(value)
    if isinstance(value, list):
        if all(isinstance(v, dict) and ("content" in v or "role" in v) for v in value):
            return r.redact_messages(value)
        return r.redact_documents(value)
    return value


def _finish_response(r: LLMRedactor, resp: Any, on_leak: str, restore: bool) -> Any:
    """Check and restore the text in a model response, whatever its shape."""
    if isinstance(resp, str):
        return r.finish(resp, on_leak=on_leak, restore=restore)

    # OpenAI-style object: resp.choices[i].message.content
    choices = getattr(resp, "choices", None)
    if choices is None and isinstance(resp, dict):
        choices = resp.get("choices")
    if choices:
        for choice in choices:
            msg = choice.get("message") if isinstance(choice, dict) else getattr(choice, "message", None)
            if msg is None:
                continue
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            if isinstance(content, str):
                new = r.finish(content, on_leak=on_leak, restore=restore)
                if isinstance(msg, dict):
                    msg["content"] = new
                else:
                    msg.content = new
        return resp

    # Anthropic-style object: resp.content = [blocks with .text]
    blocks = getattr(resp, "content", None)
    if blocks is None and isinstance(resp, dict):
        blocks = resp.get("content")
    if isinstance(blocks, list):
        for block in blocks:
            text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if isinstance(text, str):
                new = r.finish(text, on_leak=on_leak, restore=restore)
                if isinstance(block, dict):
                    block["text"] = new
                else:
                    block.text = new
        return resp

    return resp


def guard(
    fn: Optional[F] = None,
    *,
    redactor: Optional[LLMRedactor] = None,
    on_leak: str = "redact",
    restore: bool = True,
) -> Any:
    """Decorator: redact PII in a model call's input and check its output.

    The first positional argument and the keyword arguments ``prompt``,
    ``messages``, ``system``, ``input``, ``context``, ``documents`` (and a
    few more) are redacted before ``fn`` runs. The response, a string or an
    OpenAI/Anthropic-style response object, is checked for leaked PII and
    the placeholders are swapped back.

    Every call gets a fresh vault, unless you pass a ``redactor`` to share
    one across calls (for example, one per chat session).

    Example:
        >>> @guard
        ... def ask(prompt: str) -> str:
        ...     return groq.chat.completions.create(
        ...         model="llama-3.1-8b-instant",
        ...         messages=[{"role": "user", "content": prompt}],
        ...     ).choices[0].message.content
        >>> ask("Draft a reply to jane@acme.com")   # Groq sees [EMAIL_1]
    """
    if on_leak not in ON_LEAK_CHOICES:
        raise ValueError(f"on_leak must be one of {ON_LEAK_CHOICES}, got {on_leak!r}")
    base = redactor

    def decorate(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("stream"):
                raise NotImplementedError(
                    "valencity.llm.guard does not support streamed responses yet; "
                    "call without stream=True."
                )
            r = base if base is not None else (_default().fork())
            if args:
                args = (_redact_value(r, args[0]),) + tuple(args[1:])
            for key in TEXT_KWARGS + MESSAGE_KWARGS + DOC_KWARGS:
                if key in kwargs:
                    kwargs[key] = _redact_value(r, kwargs[key])
            resp = func(*args, **kwargs)
            return _finish_response(r, resp, on_leak, restore)

        wrapper.redactor = base  # type: ignore[attr-defined]
        return wrapper  # type: ignore[return-value]

    if fn is not None:
        return decorate(fn)
    return decorate


_DEFAULT: Optional[LLMRedactor] = None


def _default() -> LLMRedactor:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = LLMRedactor()
    return _DEFAULT


class _Proxy:
    """Forwards every attribute, swapping in guarded versions of chosen paths."""

    def __init__(self, target: Any, overrides: dict):
        self._target = target
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._target, name)

    def __repr__(self) -> str:
        return f"<valencity-protected {self._target!r}>"


def protect_client(
    client: Any,
    *,
    redactor: Optional[LLMRedactor] = None,
    on_leak: str = "redact",
    restore: bool = True,
) -> Any:
    """Return a drop-in copy of an LLM client whose chat calls are guarded.

    Covers ``client.chat.completions.create`` (OpenAI, Groq and other
    OpenAI-compatible SDKs) and ``client.messages.create`` (Anthropic). All
    other attributes work as before.

    Example:
        >>> from groq import Groq
        >>> client = protect_client(Groq())
        >>> client.chat.completions.create(model=..., messages=[...])
    """
    opts = dict(redactor=redactor, on_leak=on_leak, restore=restore)
    overrides = {}

    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None)
    if completions is not None and hasattr(completions, "create"):
        guarded = guard(completions.create, **opts)
        overrides["chat"] = _Proxy(chat, {"completions": _Proxy(completions, {"create": guarded})})

    messages = getattr(client, "messages", None)
    if messages is not None and hasattr(messages, "create"):
        overrides["messages"] = _Proxy(messages, {"create": guard(messages.create, **opts)})

    if not overrides:
        raise TypeError(
            "protect_client found neither client.chat.completions.create nor "
            "client.messages.create; wrap your call with @guard instead."
        )
    return _Proxy(client, overrides)


__all__ = ["guard", "protect_client"]
