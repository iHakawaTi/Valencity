from types import SimpleNamespace

import pytest

from valencity.llm import LLMRedactor, PIILeakError, guard, protect_client, redact_for_llm


def test_redact_and_restore_round_trip():
    r = LLMRedactor()
    text = "Email jane@acme.com, again jane@acme.com, or call +962 79 123 4567"
    safe = r.redact(text)
    assert "jane@acme.com" not in safe and "+962" not in safe
    assert safe.count("[EMAIL_1]") == 2 and "[PHONE_1]" in safe
    assert r.restore(safe) == text


def test_restore_leaves_unknown_placeholders():
    r = LLMRedactor()
    assert r.restore("see [EMAIL_9]") == "see [EMAIL_9]"


def test_dates_are_kept_by_default():
    assert LLMRedactor().redact("meeting on 2026-12-14") == "meeting on 2026-12-14"


def test_redact_messages_handles_parts_and_does_not_mutate():
    msgs = [
        {"role": "system", "content": "You help with support."},
        {"role": "user", "content": [{"type": "text", "text": "I am bob@x.io"}, {"type": "image_url", "image_url": {"url": "u"}}]},
    ]
    out = LLMRedactor().redact_messages(msgs)
    assert out[1]["content"][0]["text"] == "I am [EMAIL_1]"
    assert out[1]["content"][1] == msgs[1]["content"][1]
    assert msgs[1]["content"][0]["text"] == "I am bob@x.io"


def test_redact_documents_shapes():
    doc_obj = SimpleNamespace(page_content="card 4111 1111 1111 1111", metadata={"src": "a"})
    docs = ["mail a@b.io", {"text": "ip 10.1.2.3", "id": 1}, doc_obj]
    r = LLMRedactor()
    out = r.redact_documents(docs)
    assert out[0] == "mail [EMAIL_1]"
    assert out[1] == {"text": "ip [IP_ADDRESS_1]", "id": 1}
    assert out[2].page_content == "card [CREDIT_CARD_1]" and out[2].metadata == {"src": "a"}
    assert doc_obj.page_content == "card 4111 1111 1111 1111"


def test_check_output_policies():
    r = LLMRedactor()
    assert r.check_output("write to admin@corp.com", on_leak="redact").text == "write to [REDACTED_EMAIL]"
    assert r.check_output("write to admin@corp.com", on_leak="allow").leaked
    with pytest.raises(PIILeakError):
        r.check_output("write to admin@corp.com", on_leak="block")
    with pytest.raises(ValueError):
        r.check_output("x", on_leak="nope")


def test_guard_on_plain_function():
    seen = {}

    @guard
    def ask(prompt):
        seen["prompt"] = prompt
        return "I will email [EMAIL_1] now"

    assert ask("write to sam@site.org") == "I will email sam@site.org now"
    assert seen["prompt"] == "write to [EMAIL_1]"


def test_guard_blocks_leaks():
    @guard(on_leak="block")
    def ask(prompt):
        return "try root@leak.io"

    with pytest.raises(PIILeakError):
        ask("hello")


def test_guard_refuses_streaming():
    @guard
    def ask(prompt, stream=False):
        return ""

    with pytest.raises(NotImplementedError):
        ask("hi", stream=True)


class _FakeOpenAI:
    """Mimics client.chat.completions.create from OpenAI / Groq."""

    def __init__(self):
        self.sent = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = "untouched"

    def _create(self, model, messages, **kw):
        self.sent = messages
        reply = "Sure, I'll call " + messages[-1]["content"].split()[-1]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


class _FakeAnthropic:
    def __init__(self):
        self.sent = None
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, model, messages, system=None, **kw):
        self.sent = (system, messages)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Noted [EMAIL_1]")])


def test_protect_openai_style_client():
    raw = _FakeOpenAI()
    client = protect_client(raw)
    resp = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "phone (212) 555-0147"}])
    assert raw.sent[-1]["content"] == "phone [PHONE_1]"
    assert resp.choices[0].message.content == "Sure, I'll call (212) 555-0147"
    assert client.models == "untouched"


def test_protect_anthropic_style_client():
    raw = _FakeAnthropic()
    client = protect_client(raw)
    resp = client.messages.create(model="m", system="user is a@b.io", messages=[{"role": "user", "content": "hi a@b.io"}])
    assert raw.sent[0] == "user is [EMAIL_1]"
    assert raw.sent[1][0]["content"] == "hi [EMAIL_1]"
    assert resp.content[0].text == "Noted a@b.io"


def test_protect_client_rejects_unknown_objects():
    with pytest.raises(TypeError):
        protect_client(object())


def test_redact_for_llm_helper():
    safe, r = redact_for_llm("key AKIAABCDEFGHIJKLMNOP")
    assert safe == "key [API_KEY_1]"
    assert r.restore(safe) == "key AKIAABCDEFGHIJKLMNOP"
