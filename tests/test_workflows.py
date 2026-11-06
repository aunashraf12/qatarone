from agent import local_extract, process_message, redact_sensitive
from knowledge import SERVICES, get_service, search_services
from workflows import get_missing_question, make_plan, new_state


def test_source_records_are_official():
    assert len(SERVICES) >= 4
    for service in SERVICES:
        assert service["source_url"].startswith("https://")
        assert any(domain in service["source_url"] for domain in ["moi.gov.qa", "km.qa", "phcc.gov.qa"])


def test_move_home_requests_missing_detail(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    answer, markdown, titles, state, status = process_message(
        "I am moving into a rented apartment in Lusail", new_state()
    )
    assert state["intent"] == "move_home"
    assert state["facts"]["renting"] is True
    assert state["last_question"] == "lease_authenticated"
    assert "authenticated" in answer
    assert "moi.gov.qa" in markdown
    assert "km.qa" in markdown
    assert status == "offline"


def test_followup_yes_no_with_state(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    _, _, _, state, _ = process_message("I'm renting a new apartment", new_state())
    assert state["last_question"] == "lease_authenticated"
    _, markdown, _, state, _ = process_message("no", state)
    assert state["facts"]["lease_authenticated"] is False
    assert state["last_question"] == "utilities_arranged"
    assert "lease may need authentication" in markdown
    _, _, _, state, _ = process_message("yes", state)
    assert state["facts"]["utilities_arranged"] is True
    assert state["last_question"] is None


def test_no_rental_question_for_owner(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    _, _, _, state, _ = process_message("I own my new home and I'm moving", new_state())
    assert state["facts"]["renting"] is False
    assert state["last_question"] == "utilities_arranged"


def test_health_card_eligibility_question(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    _, markdown, _, state, _ = process_message("I need a PHCC health card", new_state())
    assert state["last_question"] == "valid_qid_one_year"
    assert "phcc.gov.qa" in markdown
    _, markdown, _, state, _ = process_message("no", state)
    assert state["last_question"] is None
    assert "Check eligibility" in markdown


def test_health_center_requires_conditions(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    _, markdown, _, state, _ = process_message("I want to change my health center", new_state())
    assert state["intent"] == "change_health_center"
    assert state["last_question"] == "has_health_card"
    assert "Change your PHCC health center" in markdown


def test_redaction():
    redacted = redact_sensitive("My QID is 12345678901 and email is someone@example.com")
    assert "12345678901" not in redacted
    assert "someone@example.com" not in redacted


def test_search_finds_known_services():
    assert get_service("kahramaa_moving")["agency"] == "Kahramaa"
    assert any("PHCC" in s["agency"] for s in search_services("health card PHCC"))
