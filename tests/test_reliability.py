"""Unit tests for the pieces whose failure modes matter most: the model client, matching, parsing, storage."""
import logging

import pytest

import documents
import facts
import llm
import matching
import storage


class HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"http {status}")
        self.response = type("R", (), {"status_code": status})()


def client_with(replies, retries=2):
    """A QwenClient whose transport plays back ``replies`` (strings or exceptions) in order."""
    sleeps = []
    client = llm.QwenClient(llm.LLMConfig(token="hf_secret_test_token", max_retries=retries), sleep=sleeps.append)
    queue = list(replies)
    calls = []

    def complete(messages, max_tokens, json_mode):
        calls.append(messages)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    client._complete = complete
    return client, calls, sleeps


def need_dict(data):
    if not isinstance(data, dict) or "ok" not in data:
        raise ValueError("missing 'ok'")
    return data


# --------------------------------------------------------------------------- model client
def test_no_token_is_reported_as_offline_not_live():
    result = llm.QwenClient(llm.LLMConfig(token=None)).chat([{"role": "user", "content": "hi"}])
    assert not result.ok and result.status == "offline" and result.category == "no_token" and result.attempts == 0


@pytest.mark.parametrize("status,category,retried", [(401, "auth", False), (403, "forbidden", False), (404, "not_found", False),
                                                    (429, "rate_limited", True), (503, "unavailable", True)])
def test_http_errors_are_classified_and_only_transient_ones_retry(status, category, retried):
    client, calls, sleeps = client_with([HTTPError(status)] * 3)
    result = client.chat([{"role": "user", "content": "hi"}])
    assert not result.ok and result.status == "degraded" and result.category == category and result.http_status == status
    assert len(calls) == (3 if retried else 1)
    assert sleeps == ([0.6, 1.2] if retried else [])                    # bounded exponential backoff
    assert result.user_message and "hf_secret" not in result.user_message


def test_transient_failure_then_success():
    client, calls, _ = client_with([TimeoutError("timed out"), "fine"])
    result = client.chat([{"role": "user", "content": "hi"}])
    assert result.ok and result.status == "live" and result.attempts == 2 and result.text == "fine"


def test_structured_output_gets_exactly_one_repair_attempt():
    client, calls, _ = client_with(["I think the answer is yes", '{"ok": true}'])
    result = client.structured("sys", "user", need_dict)
    assert result.ok and result.repaired and result.data == {"ok": True} and len(calls) == 2
    assert "not valid" in calls[1][-1]["content"]
    client, calls, _ = client_with(["nope", "still nope", '{"ok": true}'])
    result = client.structured("sys", "user", need_dict)
    assert not result.ok and result.category == "malformed" and len(calls) == 2      # no third try


def test_json_is_extracted_from_thinking_and_fences():
    assert llm.parse_json('<think>hmm {"a": 1}</think>\n```json\n{"ok": true}\n```') == {"ok": True}
    with pytest.raises(ValueError):
        llm.parse_json("")


def test_logs_and_reprs_never_contain_the_token_or_content(caplog):
    client, _, _ = client_with([HTTPError(429)] * 3 + ['{"ok": true}'])
    with caplog.at_level(logging.DEBUG, logger="qatarone.llm"):
        client.chat([{"role": "user", "content": "my secret message 29860812345"}])
        client.structured("sys", "another private message", need_dict)
    text = caplog.text + repr(client.config) + str(client.last.public())
    assert "hf_secret_test_token" not in text and "secret message" not in text and "private message" not in text
    assert "request_id=" in caplog.text and "category=rate_limited" in caplog.text and "latency_ms=" in caplog.text


def test_provider_and_model_are_configurable(monkeypatch):
    monkeypatch.setenv("HF_PROVIDER", "together")
    monkeypatch.setenv("HF_MODEL", "Qwen/Other")
    monkeypatch.setenv("HF_TIMEOUT", "7")
    monkeypatch.setenv("HF_MAX_RETRIES", "9")
    config = llm.LLMConfig.from_env()
    assert (config.provider, config.model, config.timeout, config.max_retries) == ("together", "Qwen/Other", 7.0, 4)
    monkeypatch.delenv("HF_MODEL")
    assert llm.LLMConfig.from_env().model == "Qwen/Qwen3.8-27B"


def test_health_check_makes_one_attempt():
    client, calls, _ = client_with([HTTPError(503)] * 3)
    result = client.health_check()
    assert len(calls) == 1 and result.category == "unavailable" and client.config.max_retries == 2


# --------------------------------------------------------------------------- matching
def test_every_catalog_service_is_a_current_source_backed_record():
    for goal in matching.catalog().values():
        assert goal["service_ids"], goal["id"]
        for sid in goal["service_ids"]:
            assert matching.service_usable(sid), f"{goal['id']} -> {sid}"
        for fact in goal.get("premises", {}):
            assert fact in facts.known_facts()


@pytest.mark.parametrize("message,expected", [
    ("I need to renew my QID and health card.", ["qid.renew", "health_card.renew"]),
    ("Driving license renewal and vehicle registration", ["driving_license.renew", "vehicle_registration.renew"]),
    ("أبغى أجدد الإقامة والبطاقة الصحية", ["qid.renew", "health_card.renew"]),
    ("I want to renew my اقامة and رخصة القيادة", ["qid.renew", "driving_license.renew"]),
    ("تجديد استمارة السيارة ودفع المخالفات", ["vehicle_registration.renew", "traffic_violations.pay"]),
    ("I lost my QID", ["qid.replace"]),
    ("I already have a valid QID and want to renew my driving license", ["driving_license.renew"]),
    ("I want to sponsor my wife and kids", ["event.family_sponsorship"]),
    ("I'm relocating to Qatar for work", ["event.relocate_work"]),
])
def test_multi_intent_detection(message, expected):
    assert [m.get("catalog_id") for m in matching.find_mentions(message)["goals"]] == expected


def test_relevance_gate_rejects_lexical_accidents():
    for junk in ("I want to buy bitcoin", "passport renewal for my cat", "golden visa", "tell me a joke"):
        assert matching.resolve_query(junk)["status"] == "unsupported", junk
    assert matching.resolve_query("book driving test")["status"] == "resolved"
    for hit in matching.search("renew fishing license"):
        assert hit["coverage"] >= 0.7 and hit["verification_status"] in ("source_extracted", "reviewed")


def test_fact_reading_is_explicit_only():
    assert facts.extract_facts("I need to renew my QID") == {}                      # a mention is not a fact
    assert facts.extract_facts("I meant driving license, not QID") == {}            # dropping a goal is not a fact
    assert facts.extract_facts("my QID has expired") == {"kb.has_valid_qid": False}
    assert facts.extract_facts("medical is done but no fingerprints yet") == {"kb.medical_exam_completed": True, "kb.fingerprints_registered": False}
    assert facts.extract_facts("لا", ["kb.has_metrash_account"]) == {"kb.has_metrash_account": False}
    assert facts.extract_facts("no, I have some fines", ["kb.no_outstanding_traffic_violations"]) == {"kb.no_outstanding_traffic_violations": False}
    assert all(not q.startswith("Please confirm") for q in map(facts.question_for, facts.known_facts()))


def test_qid_renewal_does_not_require_a_valid_qid():
    """Regression: the engine used to ask for the very state a renewal produces."""
    from journey_engine.knowledge_provider import knowledge_catalog
    deps = knowledge_catalog().dependencies_for_task("svc.renew-residence-permit-for-expatriates")
    assert not any(d.requirement and "kb.has_valid_qid" in d.requirement.fact_ids() for d in deps)
    chain = knowledge_catalog().dependencies_for_task("svc.activate-your-kahramaa-account")
    assert any(d.type.value == "task" and d.prerequisite_task_ids == ["svc.customers-registration-in-kahramaa-website"] for d in chain)


# --------------------------------------------------------------------------- documents and storage
def test_dates_and_validation():
    assert documents.parse_date("14/03/1990") == "1990-03-14" and documents.parse_date("02 Feb 2031") == "2031-02-02"
    assert documents.parse_date("2027-09-30") == "2027-09-30" and documents.parse_date("31/02/2027") is None
    assert documents.mask("qid_number", "29860812345") == "•••••••2345"


def test_arabic_document_labels(tmp_path):
    from datetime import date
    doc = documents.ingest("data/samples/sample_qid_card_ar.txt", today=date(2026, 11, 6))
    values = {f["field"]: f["value"] for f in doc["fields"]}
    assert doc["type"] == "qid_card" and values["qid_number"] == "29860812345" and values["qid_expiry"] == "2027-09-30"
    image = tmp_path / "qid_photo.png"
    image.write_bytes(b"\x89PNG not really")
    unreadable = documents.ingest(image)
    assert unreadable["status"] == "unreadable" and "image could not be opened" in unreadable["problem"]
    assert unreadable["type"] == "qid_card" and all(not f["value"] for f in unreadable["fields"])   # typed-in fields still offered


def test_storage_rejects_bad_keys_and_never_stores_the_raw_key(tmp_path, monkeypatch):
    monkeypatch.setenv("QATARONE_DB", str(tmp_path / "s.db"))
    key = storage.new_key()
    assert storage.save_journey({"journey_key": key, "goals": ["x"]}) and storage.load_journey(key)["goals"] == ["x"]
    assert not storage.save_journey({"journey_key": "../../etc"}) and storage.load_journey("' OR 1=1 --") is None
    assert storage.load_journey(storage.new_key()) is None
    assert key.encode() not in (tmp_path / "s.db").read_bytes()
    assert storage.delete_journey(key) and storage.load_journey(key) is None


def test_pdf_with_text_layer_is_read():
    from datetime import date
    doc = documents.ingest("data/samples/sample_qid_card.pdf", today=date(2026, 11, 6))
    values = {f["field"]: f for f in doc["fields"]}
    assert doc["type"] == "qid_card" and values["qid_number"]["value"] == "29860812345"
    assert values["date_of_birth"]["value"] == "" and values["date_of_birth"]["flag"]      # absent in the PDF: flagged, not invented


def test_truncated_answer_is_retried_with_a_larger_budget_not_a_repair_prompt():
    """Reasoning models can spend the whole budget thinking; the retry must raise the budget."""
    client = llm.QwenClient(llm.LLMConfig(token="hf_secret_test_token", max_tokens=1000), sleep=lambda s: None)
    budgets = []

    def complete(messages, max_tokens, json_mode):
        budgets.append((max_tokens, len(messages)))
        client._finish_reason = "length" if len(budgets) == 1 else "stop"
        return "<think>long reasoning that never reaches the" if len(budgets) == 1 else '{"ok": true}'
    client._complete = complete
    result = client.structured("sys", "user", need_dict)
    assert result.ok and result.repaired and budgets == [(1000, 2), (3000, 2)]      # same prompt, 3x budget
    always_cut = llm.QwenClient(llm.LLMConfig(token="hf_secret_test_token"), sleep=lambda s: None)

    def cut(messages, max_tokens, json_mode):
        always_cut._finish_reason = "length"
        return ""
    always_cut._complete = cut
    failed = always_cut.structured("sys", "user", need_dict)
    assert not failed.ok and failed.category == "malformed" and failed.detail == "truncated" and failed.finish_reason == "length"
    assert failed.public()["detail"] == "truncated"


def test_rejection_reason_is_reported_without_content():
    client, _, _ = client_with(["sorry, I cannot do that", "still prose with secret 29860812345"])
    result = client.structured("sys", "user", need_dict)
    assert result.detail == "not_json" and "29860812345" not in str(result.public())
    client, _, _ = client_with(['{"wrong": 1}', '{"wrong": 2}'])
    assert client.structured("sys", "user", need_dict).detail == "schema"


def test_understanding_tolerates_loose_model_json(monkeypatch, tmp_path):
    import conversation
    monkeypatch.setenv("QATARONE_DB", str(tmp_path / "v.db"))
    validate = conversation._validator(conversation.new_state())
    u = validate({"language": "en", "goals": ["qid.renew", "sort out the car registration", {"catalog_id": None, "object": "vehicle_registration"}],
                  "remove_goals": None, "facts": None, "choice": "2"})
    assert u["goals"][0] == {"catalog_id": "qid.renew"} and u["goals"][1] == {"query": "sort out the car registration"}
    assert u["goals"][2]["object"] == "vehicle_registration" and u["facts"] == {} and u["removals"] == []
    with pytest.raises(ValueError):
        validate(["not", "an", "object"])
    assert [m.get("catalog_id") for m in matching.find_mentions("my iqama ran out last month")["goals"]] == ["qid.renew"]
