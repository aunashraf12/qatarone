"""Routing, model-written replies and honest status labels. The model is always mocked here (no network);
``scripts/live_conversation.py`` runs the same scenarios against the real model."""
import json

import conversation
import journey
import llm

BASE = ('{"language":"en","goals":[],"remove_goals":[],"facts":{},"unsure":false,"choice":null,"question":null,'
        '"command":null,"smalltalk":null,"route":"casual"}')
RENEW_QID = BASE.replace('"goals":[]', '"goals":[{"catalog_id":"qid.renew","object":null,"search_query":null}]').replace('"casual"', '"service"')


def understood(**changes):
    data = json.loads(BASE)
    data.update(changes)
    return json.dumps(data)


def mock_model(monkeypatch, understanding, writer=None, chat=None, fail=None):
    """``understanding``: JSON string, or a function of the payload. ``writer``/``chat``: function(payload) -> text.
    ``fail``: set of call kinds ("understand", "write", "chat") that raise a timeout. Returns the call log."""
    client = llm.QwenClient(llm.LLMConfig(token="fake-token-for-tests", max_retries=0), sleep=lambda s: None)
    calls = []

    def fake(messages, max_tokens, json_mode):
        system = messages[0]["content"]
        kind = "write" if system == conversation.WRITER_PROMPT else "chat" if system == conversation.CHAT_PROMPT else "understand"
        payload = json.loads(messages[1]["content"]) if kind != "chat" else json.loads(messages[-1]["content"])
        calls.append({"kind": kind, "payload": payload, "messages": messages})
        if fail and kind in fail:
            raise TimeoutError("request timed out")
        if kind == "write":
            return writer(payload) if writer else ""
        if kind == "chat":
            return chat(payload) if chat else ""
        return understanding(payload) if callable(understanding) else understanding
    monkeypatch.setattr(client, "_complete", fake)
    llm.set_client(client)
    return calls


def kinds(calls):
    return [c["kind"] for c in calls]


# --------------------------------------------------------------------------- routing
def test_greeting_is_answered_by_the_model_without_retrieval_or_a_workflow(offline_app, monkeypatch):
    calls = mock_model(monkeypatch, understood(smalltalk="greeting"), chat=lambda p: "Hey! Good to see you. What are you working on today?")
    state, reply = conversation.handle_message(None, "hi")
    assert reply == "Hey! Good to see you. What are you working on today?" and kinds(calls) == ["understand", "chat"]
    assert not state["goals"] and state["pending"] is None and not state["execution"]
    assert state["ai"]["route"] == "casual" and state["ai"]["understanding"] == "model" and state["ai"]["reply"] == "model"
    badge = offline_app.model_badge(state)
    assert "Live AI" in badge and "wrote this reply" in badge and "official records" not in badge


def test_unrelated_question_is_declined_and_never_becomes_a_service_search(offline_app, monkeypatch):
    # the model labels it out of scope but also (wrongly) proposes a search: the route wins, nothing is searched
    calls = mock_model(monkeypatch, understood(route="out_of_scope", goals=[{"catalog_id": None, "object": None, "search_query": "name"}]),
                       chat=lambda p: "That one's outside what I can help with, but I'm happy to help with a government service.")
    state, reply = conversation.handle_message(None, "what is the capital of France?")
    assert "outside what I can help with" in reply and not state["goals"] and "Trade Name" not in reply
    assert state["ai"]["route"] == "out_of_scope" and calls[1]["payload"]["KIND"] == "out_of_scope"


def test_a_concrete_service_request_outranks_a_casual_label(offline_app, monkeypatch):
    mock_model(monkeypatch, RENEW_QID.replace('"service"', '"casual"'), writer=lambda p: p["DRAFT"])
    state, _ = conversation.handle_message(None, "hey, can you renew my QID")
    assert state["ai"]["route"] == "service" and journey.journey_service_ids(state)


def test_short_followup_answers_use_history_and_small_talk_keeps_the_open_question(offline_app, monkeypatch):
    def model(payload):
        if payload["MESSAGE"] == "expired":
            assert payload["PENDING_QUESTION"] == ["kb.has_valid_qid"] and "still valid" in payload["PENDING_QUESTION_TEXT"]
            assert payload["RECENT_TURNS"].startswith("user: I need to renew my QID") and "assistant: " in payload["RECENT_TURNS"]
            return understood(route="followup", facts={"kb.has_valid_qid": False})
        if payload["MESSAGE"] == "are you a robot?":
            return understood(route="casual", smalltalk="identity")
        return understood(route="service", goals=[{"catalog_id": "qid.renew", "object": None, "search_query": None},
                                                  {"catalog_id": "health_card.renew", "object": None, "search_query": None}])
    calls = mock_model(monkeypatch, model, writer=lambda p: p["DRAFT"], chat=lambda p: "I'm an AI assistant, not a person.")
    state, first = conversation.handle_message(None, "I need to renew my QID and health card")
    assert state["pending"] == {"kind": "facts", "fact_ids": ["kb.has_valid_qid"]}
    services = set(journey.journey_service_ids(state))
    state, reply = conversation.handle_message(state, "are you a robot?")                           # small talk mid-plan
    assert reply.startswith("I'm an AI assistant, not a person.") and "Is your QID still valid" in reply      # question is restated
    assert set(journey.journey_service_ids(state)) == services and state["pending"]["kind"] == "facts"
    assert [m["role"] for m in calls[-1]["messages"]][:3] == ["system", "user", "assistant"]        # chat sees the history
    state, reply = conversation.handle_message(state, "expired")
    assert state["facts"]["kb.has_valid_qid"] is False and state["ai"]["route"] == "followup"
    assert len(state["history"]) == 6


# --------------------------------------------------------------------------- grounded wording and its guard
def test_model_words_the_grounded_reply_and_links_are_restored_exactly(offline_app, monkeypatch):
    calls = mock_model(monkeypatch, RENEW_QID, writer=lambda p: "Sure, let's sort that out. " + p["DRAFT"])
    state, reply = conversation.handle_message(None, "need to sort out my QID renewal pls")
    draft = calls[-1]["payload"]["DRAFT"]
    assert "(link:1)" in draft and "https://" not in draft                       # the model never sees a URL it could mangle
    assert reply.startswith("Sure, let's sort that out.") and "(https://hukoomi.gov.qa/en/services/renew-residence-permit-for-expatriates)" in reply
    assert "link:" not in reply and state["ai"]["reply"] == "model" and state["ai"]["route"] == "service"
    badge = offline_app.model_badge(state)
    assert "Live AI" in badge and "wrote this reply from official records" in badge


def test_natural_rewording_is_accepted():
    draft = ("Got it: **Move into a new home**. That involves 3 official services.\n\n**Authenticate a Property Rental Contract** is a "
             "Ministry of Justice service. Official fee: For three original copies: QR100; any additional copy: QR50. ([official page](link:1))\n\n"
             "“Register Moving to New Premises” lists your Lease contract, valid for family members below 18.")
    names = ["Authenticate a Property Rental Contract", "Register Moving to New Premises"]
    natural = ("Congratulations on the move! There are three official services to handle.\n\n1. **Authenticate a Property Rental Contract** "
               "(Ministry of Justice): QR100 for three original copies and QR50 for each extra copy. See the [official page](link:1).\n\n"
               "2. “Register Moving to New Premises,” which lists your lease contract (family members below 18 are covered).")
    assert conversation.check_rewrite(draft, natural, names) == ""               # counts spelled out, list numbers, goal label dropped
    assert conversation.check_rewrite(draft, natural.replace("QR100", "QR ١٠٠"), names) == ""      # Arabic digits, same amount


def test_rewrite_guard_rejects_changed_facts():
    draft = "**Renew QID** costs QR 100 within 30 days. The official text says: “valid passport” ([official page](link:1)) ([portal](link:2))"
    ok = "Renew QID is QR 100, due within 30 days; you need a “valid passport”. See the [official page](link:1) or the [portal](link:2)."
    names = ["Renew QID"]
    assert conversation.check_rewrite(draft, ok, names) == ""
    assert conversation.check_rewrite(draft, ok.replace("(link:2)", "(link:3)"), names) == "links_changed"
    assert conversation.check_rewrite(draft, ok.replace(" or the [portal](link:2)", ""), names) == "links_changed"           # dropped
    assert conversation.check_rewrite(draft, ok + " More at https://example.com", names) == "links_changed"                  # added
    assert conversation.check_rewrite(draft, ok.replace("(link:1)", "(httpshukoomi.gov.qa/x)"), names) == "links_changed"    # mangled
    assert conversation.check_rewrite(draft, ok.replace("QR 100", "QR 150"), names) == "numbers_changed"
    assert conversation.check_rewrite(draft, ok.replace("QR 100", "a fee"), names) == "numbers_changed"                      # amount dropped
    assert conversation.check_rewrite(draft, ok + " It takes 5 days.", names) == "numbers_changed"                           # invented
    assert conversation.check_rewrite(draft, ok.replace("Renew QID", "Renew ID"), names) == "names_changed"
    assert conversation.check_rewrite(draft, ok.replace("valid passport", "a passport"), names) == "quotes_changed"
    followup = "“Renew QID” comes after **Health Card**. Upload your QID card."              # no citation here: names may be paraphrased
    assert conversation.check_rewrite(followup, "Your QID renewal comes after the health card, so upload your QID card.", ["Renew QID", "Health Card"]) == ""
    assert conversation.check_rewrite(draft, "", names) == "empty"
    masked, refs = conversation.mask_links("a (https://x.gov.qa/1) b (https://x.gov.qa/2) c (https://x.gov.qa/1)")
    assert masked == "a (link:1) b (link:2) c (link:1)" and refs == {"link:1": "https://x.gov.qa/1", "link:2": "https://x.gov.qa/2"}


def test_rejected_wording_gets_one_repair_attempt_then_the_grounded_draft(offline_app, monkeypatch):
    attempts = []

    def writer(payload):
        attempts.append(1)
        return payload["DRAFT"] + " The fee is QR 999." if len(attempts) == 1 else "All set. " + payload["DRAFT"]
    calls = mock_model(monkeypatch, RENEW_QID, writer=writer)
    state, reply = conversation.handle_message(None, "renew my QID")
    assert len(attempts) == 2 and reply.startswith("All set.") and "999" not in reply and state["ai"]["reply"] == "model"
    assert "cannot be used because" in calls[-1]["messages"][-1]["content"]              # the model was told what was wrong
    calls = mock_model(monkeypatch, RENEW_QID, writer=lambda p: p["DRAFT"] + " The fee is QR 999.")
    state, reply = conversation.handle_message(None, "renew my QID")
    assert kinds(calls) == ["understand", "write", "write"] and "999" not in reply
    assert state["ai"]["reply"] == "fallback" and state["ai"]["reply_reason"] == "numbers_changed"
    assert "Renew Residence Permit For Expatriates" in reply and "hukoomi.gov.qa" in reply      # the fallback is the cited, specific draft
    badge = offline_app.model_badge(state)
    assert "Live AI" not in badge and "AI understood your message" in badge and "numbers_changed" not in badge and "999" not in badge


# --------------------------------------------------------------------------- failures and labels
def test_failed_small_talk_generation_gets_short_varied_fallbacks_not_one_template(offline_app, monkeypatch):
    mock_model(monkeypatch, lambda p: understood(smalltalk="greeting") if p["MESSAGE"].startswith("h") else
               understood(smalltalk="identity") if "who" in p["MESSAGE"] else understood(route="out_of_scope"), fail={"chat"})
    state, hello = conversation.handle_message(None, "hi")
    state, again = conversation.handle_message(state, "hello")
    state, who = conversation.handle_message(state, "who are you?")
    state, joke = conversation.handle_message(state, "tell me a joke")
    assert hello != again and len({hello, again, who, joke}) == 4 and all(len(r) < 200 for r in (hello, again, who, joke))
    assert "QatarOne" in who and ("outside what I can help with" in joke or "can't help with that" in joke)
    assert not state["goals"] and state["ai"]["reply"] == "fallback" and state["ai"]["reply_reason"] == "timeout"
    badge = offline_app.model_badge(state)
    assert "Live AI" not in badge and "AI understood your message" in badge and "timeout" not in badge.lower()


def test_small_talk_reply_carrying_fact_like_content_is_not_shown(offline_app, monkeypatch):
    mock_model(monkeypatch, understood(smalltalk="capability"), chat=lambda p: "Renewing a QID costs QR 500 and takes 3 working days.")
    state, reply = conversation.handle_message(None, "what can you do?")
    assert "500" not in reply and state["ai"]["reply"] == "fallback" and state["ai"]["reply_reason"] == "numbers_changed"
    assert conversation.check_chat("Happy to help! Which service do you need?") == ""
    assert conversation.check_chat("See www.example.com") == "links_changed"


def test_understanding_failure_falls_back_to_rules_and_is_labelled(offline_app, monkeypatch):
    calls = mock_model(monkeypatch, BASE, fail={"understand"})
    state, reply = conversation.handle_message(None, "I need to renew my QID")
    assert kinds(calls) == ["understand"] and state["goals"]                       # no second call is wasted on a dead model
    assert state["ai"]["status"] == "degraded" and state["ai"]["understanding"] == "rules" and state["ai"]["reply"] == "fallback"
    assert "Offline fallback" in offline_app.model_badge(state) and "Live AI" not in offline_app.model_badge(state)


def test_rules_rescuing_an_empty_model_answer_is_labelled(offline_app, monkeypatch):
    mock_model(monkeypatch, BASE, writer=lambda p: "")
    state, reply = conversation.handle_message(None, "I need to renew my QID")
    assert state["goals"] and state["ai"]["status"] == "live"
    assert state["ai"]["understanding"] == "rules" and state["ai"]["reply"] == "fallback" and state["ai"]["reply_reason"] == "empty"
    badge = offline_app.model_badge(state)
    assert "Built-in rules used for this reply" in badge and "Live AI" not in badge


def test_ai_wording_can_be_switched_off_and_buttons_are_not_credited_to_the_model(offline_app, monkeypatch):
    monkeypatch.setenv("QATARONE_AI_REPLIES", "0")
    calls = mock_model(monkeypatch, RENEW_QID, writer=lambda p: "never used")
    state, reply = conversation.handle_message(None, "renew my QID")
    assert kinds(calls) == ["understand"] and "never used" not in reply and state["ai"]["reply_reason"] == "switched_off"
    assert "AI wording is switched off" in offline_app.model_badge(state)
    conversation._mark_no_model(state)
    assert "button or upload" in offline_app.model_badge(state) and "Live AI" not in offline_app.model_badge(state)


def test_offline_mode_handles_small_talk_itself_and_never_calls_a_model(offline_app):
    state, reply = conversation.handle_message(None, "renew my QID")
    assert state["ai"]["status"] == "offline" and state["ai"]["understanding"] == "rules" and state["ai"]["reply"] == "fallback"
    assert "Offline mode" in offline_app.model_badge(state)
    for message, expected in (("what is your name", "QatarOne"), ("how are you?", "thanks"), ("what can you do?", "help")):
        fresh, answer = conversation.handle_message(None, message)
        assert expected in answer and not fresh["goals"] and "Trade Name" not in answer and fresh["ai"]["route"] == "casual"


def test_reasoning_is_switched_off_by_default_and_dropped_if_a_provider_rejects_it():
    sent = []

    class Completions:
        def create(self, **kwargs):
            sent.append(kwargs.get("extra_body"))
            if kwargs.get("extra_body"):
                error = RuntimeError("Bad request: unknown parameter")
                error.status_code = 400
                raise error
            message = type("M", (), {"content": "ok"})()
            return type("R", (), {"choices": [type("C", (), {"message": message, "finish_reason": "stop"})()]})()
    client = llm.QwenClient(llm.LLMConfig(token="fake-token-for-tests", max_retries=0), sleep=lambda s: None)
    client._client = type("Raw", (), {"chat": type("Chat", (), {"completions": Completions()})()})()
    assert client.quick_timeout() == 12.0
    result = client.chat([{"role": "user", "content": "hi"}])
    assert result.ok and sent == [{"reasoning_effort": "none"}, None]             # tried, rejected, retried without it
    client.chat([{"role": "user", "content": "hi"}])
    assert sent[-1] is None                                                       # remembered for later calls
    assert llm.LLMConfig().reasoning_effort == "none" and client.quick_timeout() is None


def test_a_newly_added_service_is_explained_in_the_chat_from_its_official_record(offline_app):
    state, reply = conversation.handle_message(None, "i need to renew my health card")
    assert "**Request to Renew Health Card** is a Hamad Medical Corporation service." in reply
    assert "Official fee: QR 100." in reply and "You apply through Hukoomi portal." in reply
    assert "(https://hukoomi.gov.qa/en/services/request-to-renew-health-card)" in reply
    state, again = conversation.handle_message(state, "i need to renew my health card")
    assert "is a Hamad Medical Corporation service" not in again          # explained once, when it is added


def test_honesty_notes_and_retrieval_dates_survive_any_rewording(offline_app, monkeypatch):
    mock_model(monkeypatch, BASE, writer=lambda p: "**Renew QID** doesn't publish a processing time. See the [official page](link:1).")
    state = conversation.new_state()
    draft = ("**Renew QID**: I checked the official page as well (retrieved 6 November 2026); the official page does not publish a "
             "processing time. ([official page](https://hukoomi.gov.qa/en/services/x))\n\n" + conversation.UNREACHABLE_NOTE)
    reply, outcome = conversation.write_reply(state, "how long?", draft, ["Renew QID"])
    assert outcome == "model" and reply.startswith("**Renew QID** doesn") and "(https://hukoomi.gov.qa/en/services/x)" in reply
    assert "_Official page retrieved 6 November 2026._" in reply and reply.endswith(conversation.UNREACHABLE_NOTE)
