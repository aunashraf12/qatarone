"""Personalized citizen dashboard (simulated demo profiles): onboarding, shortcuts, tasks, isolation, privacy.

Offline rules only (no network); the model-payload test uses a mocked client."""
import json

import citizen
import conversation
import storage
from test_model_replies import mock_model, understood

AHMED = citizen.DEMO_PROFILES[0]
SARA = citizen.DEMO_PROFILES[1]


def enter(app, profile=AHMED, state=None):
    return app.enter_profile(profile["name"], profile["qid"], profile["phone"], state)


def get(app, out, component):
    if component in app.OUTPUTS:
        return out[app.OUTPUTS.index(component)]
    return out[len(app.OUTPUTS) + app.PROFILE_OUTPUTS.index(component)]


# --------------------------------------------------------------------------- Scenario A: login
def test_demo_profile_enters_a_personalized_dashboard(offline_app):
    app = offline_app
    name, qid, phone, err = app.fill_demo(0)
    assert (name, qid, phone, err) == ("Ahmed Al-Kuwari", "30199991234", "50000000", "")
    out = enter(app)
    profile = get(app, out, app.profile_state)
    assert profile["first_name"] == "Ahmed" and profile["qid_masked"] == "*******1234"
    assert "qid" not in profile and "phone" not in profile          # full identifiers are never kept
    assert get(app, out, app.onboarding)["visible"] is False and get(app, out, app.app_view)["visible"] is True
    assert "Welcome back, <em>Ahmed</em>" in get(app, out, app.welcome)
    assert "take care of today" in get(app, out, app.welcome)
    card = get(app, out, app.profile_card)
    assert "*******1234" in card and "SIMULATED PROFILE" in card
    assert "Nothing in progress yet" in get(app, out, app.tasks_view)
    assert "30199991234" not in json.dumps([o for o in out if isinstance(o, (str, dict, list))], default=str)
    assert get(app, out, app.qid_in) == ""                           # the typed QID is cleared from the page


# --------------------------------------------------------------------------- Scenario B: service shortcut
def test_update_national_address_shortcut_starts_the_existing_journey(offline_app):
    app = offline_app
    out = enter(app)
    state, profile = out[0], get(app, out, app.profile_state)
    label, _, prompt = citizen.SERVICES[0]
    assert label == "Update National Address"
    out = app.respond(prompt, state, profile)
    state = out[0]
    assert any(g.get("catalog_id") == "national_address.update" for g in state["goals"])
    tasks = get(app, out, app.tasks_view)
    assert "National Address" in tasks and "steps done" in tasks and "Approved" not in tasks and "Processing" not in tasks
    assert state["history"][-1]["content"].startswith("Got it, Ahmed.")


def test_every_service_shortcut_resolves_to_a_supported_service(offline_app):
    app = offline_app
    expected = ["national_address.update", "health_card.renew", "health_center.update", "qid.renew"]
    for (_, _, prompt), catalog_id in zip(citizen.SERVICES, expected):
        state = app.respond(prompt, None, None)[0]
        assert any(g.get("catalog_id") == catalog_id for g in state["goals"]), prompt


# --------------------------------------------------------------------------- Scenario C: natural chat
def test_natural_message_runs_the_move_workflow_and_uses_the_name_once(offline_app):
    app = offline_app
    out = enter(app)
    state, profile = out[0], get(app, out, app.profile_state)
    state = app.respond("I moved to Lusail", state, profile)[0]
    first = state["history"][-1]["content"]
    assert first.startswith("Got it, Ahmed.") and state["goals"]
    state = app.respond("what documents do I need?", state, profile)[0]
    assert "Ahmed" not in state["history"][-1]["content"]           # not repeated every turn


def test_greeting_uses_the_first_name(offline_app):
    state, reply = conversation.handle_message(None, "hello", user_name="Ahmed")
    assert reply.startswith("Hi Ahmed!") and not state["goals"]


def test_model_gets_the_first_name_but_never_the_qid_or_phone(offline_app, monkeypatch):
    calls = mock_model(monkeypatch, understood(smalltalk="greeting"), chat=lambda p: "Hello Ahmed! What can I help with?")
    out = enter(offline_app)
    offline_app.respond("hi", out[0], get(offline_app, out, offline_app.profile_state))
    sent = json.dumps([c["messages"] for c in calls], ensure_ascii=False)
    assert "USER_FIRST_NAME" in sent and "Ahmed" in sent
    assert "30199991234" not in sent and "1234" not in sent and "50000000" not in sent and "Al-Kuwari" not in sent


# --------------------------------------------------------------------------- Scenario F: isolation
def test_switching_profile_clears_chat_documents_tasks_and_stored_journey(offline_app, tmp_path):
    app = offline_app
    out = enter(app)
    state, profile = out[0], get(app, out, app.profile_state)
    sample = tmp_path / "qid.txt"
    sample.write_text(open("data/samples/sample_qid_card.txt", encoding="utf-8").read(), encoding="utf-8")
    state = app.respond("I need to update my National Address.", state, profile)[0]
    state = app.on_upload([str(sample)], state)[0]
    old_key = state["journey_key"]
    assert state["goals"] and state["documents"] and storage.load_journey(old_key)

    out = app.exit_profile(state)
    assert get(app, out, app.profile_state) is None and get(app, out, app.onboarding)["visible"] is True
    assert get(app, out, app.app_view)["visible"] is False and out[1] == ""
    assert storage.load_journey(old_key) is None

    out = enter(app, SARA, out[0])
    fresh = out[0]
    assert not fresh["goals"] and not fresh["documents"] and not fresh["history"] and not fresh["forms"]
    assert fresh["journey_key"] != old_key
    assert "Welcome back, <em>Sara</em>" in get(app, out, app.welcome)
    assert "Nothing in progress yet" in get(app, out, app.tasks_view)
    assert get(app, out, app.report_file)["visible"] is False and get(app, out, app.form_files)["visible"] is False


def test_entering_a_profile_discards_a_journey_restored_from_the_browser(offline_app):
    app = offline_app
    previous = app.respond("I need to renew my QID.", None, None)[0]
    key = previous["journey_key"]
    restored = app.on_load(key)[0]                                  # page reload restores into the hidden app
    assert restored["goals"]
    fresh = enter(app, SARA, restored)[0]
    assert not fresh["goals"] and storage.load_journey(key) is None


# --------------------------------------------------------------------------- Scenario G: invalid input
def test_invalid_details_show_a_message_and_change_nothing(offline_app):
    app = offline_app
    cases = [("", "", ""), ("1234", "30199991234", "50000000"), ("Ahmed", "301999", "50000000"),
             ("Ahmed Ali", "28763412345", "50000000"), ("Ahmed Ali", "30199991234", "55123456"),
             ("Ahmed Ali", "30199991234", "12345678"), ("<script>x</script>", "abc", "+974 5000 0000")]
    for name, qid, phone in cases:
        out = app.enter_profile(name, qid, phone, None)
        errors = get(app, out, app.onboard_errors)
        assert 'role="alert"' in errors and "<script>" not in errors, (name, qid, phone)
        assert out[0] == app.gr.update() and get(app, out, app.app_view) == app.gr.update()


def test_validation_messages_are_specific():
    _, errors = citizen.validate("Ahmed Ali", "28763412345", "50000000")
    assert any("synthetic" in e and "real QID" in e for e in errors)
    _, errors = citizen.validate("Ahmed Ali", "30199991234", "55123456")
    assert any("000000" in e for e in errors)
    profile, errors = citizen.validate("  أحمد   الكواري ", "٣٠١٩٩٩٩١٢٣٤", "+974 5000 0000")
    assert not errors and profile["first_name"] == "أحمد" and profile["qid_masked"] == "*******1234"
