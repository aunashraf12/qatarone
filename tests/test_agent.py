import os
from types import SimpleNamespace

from agent import model_extract, process_message, redact_sensitive
from workflows import new_state


def test_ai_extraction_with_mocked_hf(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "fake-hf-token-only-for-tests")
    import huggingface_hub

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["api_key"] == "fake-hf-token-only-for-tests"
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            assert "verified_retrieval" in kwargs["messages"][-1]["content"]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"intent":"move_home","facts":{"renting":true}}'))])

    monkeypatch.setattr(huggingface_hub, "InferenceClient", FakeClient)
    answer, plan, _, state, status = process_message("I am relocating to Doha and renting", new_state())
    assert status == "live"
    assert state["intent"] == "move_home"
    assert state["facts"]["renting"] is True
    assert "moi.gov.qa" in plan


def test_hf_error_falls_back_without_claiming_live(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "fake-hf-token-only-for-tests")
    import huggingface_hub

    class FailingClient:
        def __init__(self, **kwargs):
            raise RuntimeError("provider down")

    monkeypatch.setattr(huggingface_hub, "InferenceClient", FailingClient)
    answer, plan, _, state, status = process_message("I need a new PHCC health card", new_state())
    assert status == "error"
    assert state["intent"] == "new_health_card"
    assert "phcc.gov.qa" in plan


def test_sensitive_data_redacted():
    text = "My password: secretpassword and OTP: 123456. Phone 55123456, QID 12345678901"
    result = redact_sensitive(text)
    assert "secretpassword" not in result
    assert "123456" not in result
    assert "55123456" not in result
    assert "12345678901" not in result
