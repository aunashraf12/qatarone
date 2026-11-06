"""Per-turn honesty about the model: who understood the message, who wrote the reply, and the guard that
stops a model rewrite from changing official details. The model is always mocked (no network)."""
import json

import conversation
import llm

EMPTY = ('{"language":"en","goals":[],"remove_goals":[],"facts":{},"unsure":false,"choice":null,"question":null,'
         '"command":null,"smalltalk":null}')
RENEW_QID = EMPTY.replace('"goals":[]', '"goals":[{"catalog_id":"qid.renew","object":null,"search_query":null}]')


def mock_model(monkeypatch, understanding, rewrite):
    """``rewrite`` maps the grounded draft to what the model 'writes'. Returns the list of drafts it was shown."""
    client = llm.QwenClient(llm.LLMConfig(token="fake-token-for-tests"), sleep=lambda s: None)
    drafts = []

    def fake(messages, max_tokens, json_mode):
        if messages[0]["content"] == conversation.WRITER_PROMPT:
            drafts.append(json.loads(messages[-1]["content"])["DRAFT"])
            return rewrite(drafts[-1])
        return understanding
    monkeypatch.setattr(client, "_complete", fake)
    llm.set_client(client)
    return drafts


def test_model_words_the_reply_and_the_badge_says_so(offline_app, monkeypatch):
    drafts = mock_model(monkeypatch, RENEW_QID, lambda d: "<think>friendly</think>Sure, happy to help! " + d)
    state, reply = conversation.handle_message(None, "need to sort out my QID renewal pls")
    assert reply == "Sure, happy to help! " + drafts[0] and state["history"][-1]["content"] == reply
    assert state["ai"]["understanding"] == "model" and state["ai"]["reply"] == "model"
    badge = offline_app.model_badge(state)
    assert "Live AI" in badge and "wrote this reply from official records" in badge


def test_rewrite_that_invents_a_fee_is_discarded(offline_app, monkeypatch):
    drafts = mock_model(monkeypatch, RENEW_QID, lambda d: d + " The fee is QR 999.")
    state, reply = conversation.handle_message(None, "renew my QID")
    assert reply == drafts[0] and "999" not in reply
    assert state["ai"]["reply"] == "template:numbers_changed"
    assert "discarded" in offline_app.model_badge(state)


def test_rewrite_guard_covers_links_names_quotes_and_arabic_digits():
    draft = "**Renew QID**: 1. Pay QR 100. The official text says: “valid passport” ([official page](https://example.gov.qa/a))"
    assert conversation.check_rewrite(draft, "Here you go. " + draft) == ""
    assert conversation.check_rewrite(draft, draft.replace("QR 100", "QR ١٠٠")) == ""            # same number, Arabic digits
    assert conversation.check_rewrite(draft, draft.replace("example.gov.qa/a", "example.com/a")) == "links_changed"
    assert conversation.check_rewrite(draft, draft + " See https://extra.example") == "links_changed"
    assert conversation.check_rewrite(draft, draft.replace("100", "150")) == "numbers_changed"
    assert conversation.check_rewrite(draft, draft.replace("Renew QID", "Renew ID")) == "names_changed"
    assert conversation.check_rewrite(draft, draft.replace("valid passport", "a passport")) == "quotes_changed"
    assert conversation.check_rewrite(draft, "") == "empty"


def test_model_finding_nothing_is_not_overridden_by_a_search_guess(offline_app, monkeypatch):
    mock_model(monkeypatch, EMPTY, lambda d: "I'm QatarOne, an AI assistant for Qatar government services. " + d)
    state, reply = conversation.handle_message(None, "what is your name")
    assert not state["goals"] and state["pending"] is None          # no "which trade-name service do you mean?"
    assert reply.startswith("I'm QatarOne") and state["ai"]["understanding"] == "model"


def test_rules_rescuing_an_empty_model_answer_is_labelled(offline_app, monkeypatch):
    mock_model(monkeypatch, EMPTY, lambda d: "")
    state, reply = conversation.handle_message(None, "I need to renew my QID")
    assert state["goals"] and state["ai"]["status"] == "live"
    assert state["ai"]["understanding"] == "rules" and state["ai"]["reply"] == "template:empty"
    badge = offline_app.model_badge(state)
    assert "Offline rules used for this reply" in badge and "Live AI" not in badge


def test_ai_wording_can_be_switched_off_and_buttons_are_not_credited_to_the_model(offline_app, monkeypatch):
    monkeypatch.setenv("QATARONE_AI_REPLIES", "0")
    drafts = mock_model(monkeypatch, RENEW_QID, lambda d: "never used")
    state, reply = conversation.handle_message(None, "renew my QID")
    assert not drafts and "never used" not in reply and state["ai"]["reply"] == "template:switched_off"
    conversation._mark_no_model(state)
    assert "button or upload" in offline_app.model_badge(state)


def test_offline_mode_never_calls_the_writer(offline_app):
    state, reply = conversation.handle_message(None, "renew my QID")
    assert state["ai"]["status"] == "offline" and state["ai"]["understanding"] == "rules" and state["ai"]["reply"] == "template"
    assert "Offline mode" in offline_app.model_badge(state)


def test_a_newly_added_service_is_explained_in_the_chat_from_its_official_record(offline_app):
    state, reply = conversation.handle_message(None, "i need to renew my health card")
    assert "**Request to Renew Health Card** is a Hamad Medical Corporation service." in reply
    assert "Official fee: QR 100." in reply and "You apply through Hukoomi portal." in reply
    assert "(https://hukoomi.gov.qa/en/services/request-to-renew-health-card)" in reply
    state, again = conversation.handle_message(state, "i need to renew my health card")
    assert "is a Hamad Medical Corporation service" not in again          # explained once, when it is added
