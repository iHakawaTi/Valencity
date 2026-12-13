"""LLM guardrails: keep personal data out of prompts, chats and RAG documents.

Typical flow::

    from valencity.llm import LLMRedactor

    r = LLMRedactor()
    safe_messages = r.redact_messages(messages)   # PII -> [EMAIL_1], [PHONE_1]
    safe_docs = r.redact_documents(retrieved)     # same placeholders in context
    answer = call_model(safe_messages, safe_docs)
    print(r.finish(answer))                       # check for leaks, then restore

Or wrap the call once with :func:`guard`, or a whole SDK client with
:func:`protect_client`.
"""

from valencity.llm.guard import guard, protect_client
from valencity.llm.redactor import GuardResult, LLMRedactor, PIILeakError, redact_for_llm
from valencity.llm.vault import PlaceholderVault

__all__ = [
    "LLMRedactor",
    "PlaceholderVault",
    "GuardResult",
    "PIILeakError",
    "guard",
    "protect_client",
    "redact_for_llm",
]
