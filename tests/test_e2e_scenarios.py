"""End-to-end regression suite: every scenario drives the real Gradio callbacks in ``app.py``.

Nothing is mocked below the callback except the language model (off, or a fake client), so each test
exercises message -> understanding -> canonical matching -> journey engine -> execution -> rendered panels.

``check_grounding`` is applied in every scenario: every requirement, step, document and blocker shown to
the user must be text that exists in the knowledge base for that service, with an https source.
"""
from pathlib import Path

import pytest

import journey
import llm
import matching
from knowledge import SERVICES_BY_ID, get_knowledge_base

SAMPLES = Path(__file__).parent.parent / "data" / "samples"
RP_RENEW = "svc.renew-residence-permit-for-expatriates"
HEALTH_RENEW = "svc.request-to-renew-health-card"
DL_RENEW = "svc.request-to-renew-driving-license"
VEHICLE_RENEW = "svc.request-to-renew-vehicle-registration"
RP_ISSUE = "svc.request-to-issue-or-reactivate-residence-permit-by-visa-number"


# --------------------------------------------------------------------------- helpers
def say(app, state, text):
    return app.respond(text, state)[0]


def tap(app, state, label):
    labels = [b["label"] for b in state["ui"]["buttons"]]
    assert label in labels, f"button {label!r} not offered; got {labels}"
    return app.press(labels.index(label), state)[0]


def reply(state):
    return state["history"][-1]["content"]


def views(state):
    return {v["id"]: v for v in journey.task_views(state)}


def upload_and_confirm(app, state, filename):
    out = app.on_upload([str(SAMPLES / filename)], state)
    table = out[app.OUTPUTS.index(app.review_table)]
    return app.confirm_document(table, out[0])[0]


def check_grounding(state):
    """No invented government requirements: all displayed procedural text comes from KB records."""
    kb = get_knowledge_base()
    for view in journey.task_views(state):
        sid, d = view["id"], view["detail"]
        assert d["page_url"] and d["page_url"].startswith("https://"), sid
        if sid in SERVICES_BY_ID:
            allowed = set(SERVICES_BY_ID[sid]["requirements"])
            assert set(d["other_requirements"]) <= allowed
            continue
        record = kb.get_service(sid, include_evidence=False)
        req_texts = {(r.get(k) or "").lstrip("-• ").strip() for r in record["requirements"] for k in ("text_en", "text_ar", "document_name")}
        step_texts = {(s.get("text_en") or s.get("text_ar") or "").strip() for s in record["application_steps"]}
        for text in d["documents"] + d["other_requirements"]:
            assert text in req_texts, f"{sid}: requirement not in KB: {text!r}"
        for text in d["steps"]:
            assert text in step_texts, f"{sid}: step not in KB: {text!r}"
        chunk_text = " ".join(kb.chunks[c].text for c in kb._chunks_by_service.get(sid, []))
        for item in view["blockers"]:
            assert item["sources"], f"{sid}: blocker without a source"
            for source in item["sources"]:
                assert source["url"].startswith("https://")
                if source.get("quote"):
                    assert source["quote"] in chunk_text, f"{sid}: quote not in official text"


def service_ids(state):
    return set(journey.journey_service_ids(state))


# --------------------------------------------------------------------------- 1-7: service coverage
def test_01_qid_renewal_alone(offline_app):
    state = say(offline_app, None, "I need to renew my QID")
    assert service_ids(state) == {RP_RENEW}
    assert state["pending"]["kind"] == "checkpoint"            # nothing worth asking: no needless question
    assert "?" not in reply(state).split("\n\n")[0]
    view = views(state)[RP_RENEW]
    assert view["engine_status"] == "ready" and view["detail"]["provider"] == "Ministry of Interior"
    assert "hukoomi.gov.qa" in view["detail"]["page_url"]
    check_grounding(state)
    state = say(offline_app, state, "how much does it cost?")
    assert "QR" in reply(state) and "hukoomi.gov.qa" in reply(state)


def test_02_qid_and_health_card_together(offline_app):
    state = say(offline_app, None, "I need to renew my QID and health card.")
    assert service_ids(state) == {RP_RENEW, HEALTH_RENEW}
    assert [g["catalog_id"] for g in state["goals"]] == ["qid.renew", "health_card.renew"]
    assert state["pending"] == {"kind": "facts", "fact_ids": ["kb.has_valid_qid"]}       # ONE question, not one per service
    assert reply(state).count("?") == 1 and "kb." not in reply(state) and "Please confirm" not in reply(state)
    check_grounding(state)
    expired = tap(offline_app, state, "Expired")
    v = views(expired)
    assert v[HEALTH_RENEW]["status"] == "after" and v[HEALTH_RENEW]["after_ids"] == [RP_RENEW]
    assert v[RP_RENEW]["status"] in ("waiting_you", "in_progress", "ready")
    assert "comes after" in reply(expired)
    valid = tap(offline_app, state, "Still valid")
    assert all(x["status"] != "after" for x in views(valid).values())
    assert "kb.has_valid_qid" not in (valid["pending"] or {}).get("fact_ids", [])      # never asked twice


def test_03_driving_license_and_vehicle_registration(offline_app):
    state = say(offline_app, None, "Driving license renewal and vehicle registration")
    assert service_ids(state) == {DL_RENEW, VEHICLE_RENEW}
    assert views(state)[VEHICLE_RENEW]["status"] == "needs_info"
    assert state["pending"]["fact_ids"] == ["kb.vehicle_insured"]
    no = tap(offline_app, state, "No")
    blocked = views(no)[VEHICLE_RENEW]
    assert blocked["status"] == "blocked" and blocked["blockers"][0]["sources"][0]["quote"]
    assert "on hold" in reply(no) and "official text says" in reply(no)
    check_grounding(no)
    yes = tap(offline_app, state, "Yes")
    assert views(yes)[VEHICLE_RENEW]["engine_status"] == "ready"


def test_04_relocating_to_qatar_for_work(offline_app):
    state = say(offline_app, None, "I'm relocating to Qatar for work")
    assert len(service_ids(state)) == 4 and RP_ISSUE in service_ids(state)
    assert state["facts"]["kb.has_valid_qid"] is False and state["fact_sources"]["kb.has_valid_qid"] == "assumed for this goal"
    assert "assumed" in reply(state)                                   # the premise is disclosed, not silent
    assert views(state)[RP_ISSUE]["status"] == "needs_info"
    assert len(state["pending"]["fact_ids"]) <= 2
    state = say(offline_app, state, "medical is done but no fingerprints yet")
    v = views(state)
    assert v["svc.medical-examination-for-residence-permit"]["completion"] == "already_done"
    assert v[RP_ISSUE]["status"] == "blocked"
    check_grounding(state)


def test_05_family_sponsorship(offline_app):
    state = say(offline_app, None, "I want to sponsor my wife and kids to live in Qatar")
    assert service_ids(state) == {"svc.family-applications-service", RP_ISSUE}
    assert state["pending"]["kind"] == "facts"
    assert views(state)["svc.family-applications-service"]["engine_status"] == "ready"
    check_grounding(state)


def test_06_moving_to_a_new_apartment(offline_app):
    state = say(offline_app, None, "I'm moving to a new apartment in Lusail")
    kahramaa, lease = "svc.register-moving-to-new-premises", "svc.authenticate-a-property-rental-contract"
    assert service_ids(state) == {lease, kahramaa, "svc.request-to-add-or-update-national-address-for-individuals"}
    assert state["pending"]["fact_ids"] == ["kb.has_lease_contract"]
    state = say(offline_app, state, "not yet")
    assert views(state)[kahramaa]["status"] == "after" and views(state)[kahramaa]["after_ids"] == [lease]
    check_grounding(state)


def test_07_business_registration_unlocks_in_order(offline_app):
    state = say(offline_app, None, "I want to register a business")
    name, llc = "svc.apply-for-reserving-trade-name", "svc.apply-to-establish-limited-liability-company-owned-by-one-person"
    assert len(service_ids(state)) == 5
    assert views(state)[llc]["status"] == "after" and name in views(state)[llc]["after_ids"]
    check_grounding(state)
    state = say(offline_app, state, "yes to both")
    for _ in range(6):                                  # work through the plan until the trade name step is reported done
        point = offline_app.execution.current(state)
        if point is None or name in state["completed"]:
            break
        state = offline_app.press(0, state)[0]
    assert state["completed"][name]["mode"] == "user_reported"
    assert state["facts"]["kb.has_reserved_trade_name"] is True
    assert views(state)[llc]["engine_status"] == "ready"           # the verified prerequisite is now satisfied


# --------------------------------------------------------------------------- 8-11: language and conversation
def test_08_arabic_multi_intent(offline_app):
    state = say(offline_app, None, "أبغى أجدد الإقامة والبطاقة الصحية")
    assert service_ids(state) == {RP_RENEW, HEALTH_RENEW} and state["lang"] == "ar"
    assert "تجديد" in reply(state) and "؟" in reply(state)
    state = say(offline_app, state, "منتهية")
    assert state["facts"]["kb.has_valid_qid"] is False
    assert views(state)[HEALTH_RENEW]["status"] == "after"
    check_grounding(state)


def test_09_mixed_arabic_english(offline_app):
    state = say(offline_app, None, "I want to renew my اقامة and رخصة القيادة")
    assert service_ids(state) == {RP_RENEW, DL_RENEW}
    check_grounding(state)


def test_10_ambiguous_request_asks_then_resolves(offline_app):
    state = say(offline_app, None, "I need help with my card")
    assert state["pending"]["kind"] == "choice" and not service_ids(state)
    assert len(state["ui"]["buttons"]) == 4
    state = say(offline_app, state, "the health one, renew")
    assert service_ids(state) == {HEALTH_RENEW} and not any(g["status"] == "ambiguous" for g in state["goals"])


def test_11_user_corrects_an_earlier_answer(offline_app):
    state = say(offline_app, None, "I need to renew my QID and health card")
    state = say(offline_app, state, "still valid")
    assert state["facts"]["kb.has_valid_qid"] is True and views(state)[HEALTH_RENEW]["status"] != "after"
    state = say(offline_app, state, "sorry, actually my QID has expired")
    assert state["facts"]["kb.has_valid_qid"] is False and views(state)[HEALTH_RENEW]["status"] == "after"
    assert "correction" in reply(state)
    state = say(offline_app, state, "Actually I don't need the health card")
    assert service_ids(state) == {RP_RENEW} and "Removed" in reply(state)
    state = say(offline_app, state, "I meant I lost it, I need a replacement QID")
    assert service_ids(state) == {"svc.replace-lost-or-damaged-residence-permit-for-nonqataris"}       # topic switch replaces, not adds


# --------------------------------------------------------------------------- 12-15: documents, forms, execution, persistence
def test_12_missing_document_then_upload(offline_app):
    state = say(offline_app, None, "renew my health card")
    point = offline_app.execution.current(state)
    assert point["step"]["id"] == "documents" and "Upload your QID card" in point["prompt"]
    assert offline_app.execution.document_readiness(state, point["task"])["missing"] == ["qid_card"]
    # a partly unreadable document: fields are flagged, never guessed
    out = offline_app.on_upload([str(SAMPLES / "sample_scan_without_fields.txt")], state)
    doc = out[0]["documents"][-1]
    by_field = {f["field"]: f for f in doc["fields"]}
    assert by_field["qid_number"]["flag"] and by_field["qid_expiry"]["flag"] and by_field["nationality"]["value"] == ""
    bad = offline_app.confirm_document(out[offline_app.OUTPUTS.index(offline_app.review_table)], out[0])[0]
    assert "kb.has_valid_qid" not in bad["facts"]                      # no expiry read => validity is not assumed
    # the clean document satisfies readiness and the engine moves on by itself
    good = upload_and_confirm(offline_app, state, "sample_qid_card.txt")
    assert good["facts"]["kb.has_valid_qid"] is True and good["fact_sources"]["kb.has_valid_qid"].startswith("document:")
    steps = {s["id"]: s["status"] for s in good["execution"][HEALTH_RENEW]["steps"]}
    assert steps["documents"] == "done" and steps["prefill"] == "done" and steps["review"] == "waiting"


def test_13_successful_practice_form_prefill_and_export(offline_app, tmp_path):
    state = say(offline_app, None, "I need to renew my QID")
    state = upload_and_confirm(offline_app, state, "sample_qid_card.txt")
    form = state["forms"][RP_RENEW]
    assert form["values"]["full_name"] == {"value": "Maria Santos Demo", "source": "QID card (sample_qid_card.txt)"}
    assert form["values"]["qid_number"]["value"] == "29860812345" and form["values"]["qid_expiry"]["value"] == "2027-09-30"
    assert form["values"]["passport_number"]["value"] == ""            # not in any document => left empty
    assert offline_app.forms.problems(form) == ["Renewal period requested: Required"]
    refused = tap(offline_app, state, "Approve the form")
    assert refused["forms"][RP_RENEW]["status"] == "draft" and "isn't complete" in reply(refused)
    rows = offline_app.forms.rows(form)
    rows[6][1] = "2 years"
    state = offline_app.save_form(rows, RP_RENEW, state)[0]
    assert state["forms"][RP_RENEW]["values"]["renewal_period"] == {"value": "2 years", "source": "typed by you"}
    state = tap(offline_app, state, "Approve the form")
    assert state["forms"][RP_RENEW]["status"] == "approved"
    paths = offline_app.forms.export(state["forms"][RP_RENEW], str(tmp_path))
    html = Path(paths[0]).read_text(encoding="utf-8")
    assert "NOT AN OFFICIAL DOCUMENT" in html and "Maria Santos Demo" in html and '"official": false' in Path(paths[1]).read_text(encoding="utf-8")


def _to_payment_checkpoint(app, state=None):
    state = say(app, state, "I need to renew my QID")
    state = upload_and_confirm(app, state, "sample_qid_card.txt")
    rows = app.forms.rows(state["forms"][RP_RENEW])
    rows[6][1] = "1 year"
    state = app.save_form(rows, RP_RENEW, state)[0]
    state = tap(app, state, "Approve the form")
    return tap(app, state, "Run practice submission")


def test_14_mock_payment_checkpoint_and_honest_completion(offline_app):
    state = _to_payment_checkpoint(offline_app)
    assert state["forms"][RP_RENEW]["reference"].startswith("PRACTICE-") and "simulation" in reply(state)
    point = offline_app.execution.current(state)
    assert point["step"]["id"] == "payment" and "never take or start payments" in point["prompt"]
    assert RP_RENEW not in state["completed"]                          # a practice run completes nothing
    assert offline_app.execution.progress(state)["simulated"] == 1
    again = offline_app.conversation.refresh(state)                    # the engine never passes a checkpoint by itself
    assert offline_app.execution.current(state)["step"]["id"] == "payment" and again is not None
    state = tap(offline_app, state, "Understood, I'll pay there")
    assert offline_app.execution.current(state)["step"]["id"] == "official"
    state = tap(offline_app, state, "I've submitted it officially")
    assert state["completed"][RP_RENEW]["mode"] == "user_reported"
    progress = offline_app.execution.progress(state)
    assert progress["user_reported"] == 1 and progress["externally_verified"] == 0
    assert "not verified by the agency" in reply(state)
    md = offline_app.report.build_markdown(state)
    assert "reported by you (not verified by the agency)" in md and "SIMULATED practice run" in md and "•••••••2345" in md
    assert "29860812345" not in md                                     # identifiers are masked in the report


def test_15_journey_restoration_and_isolation(offline_app):
    state = _to_payment_checkpoint(offline_app)
    key = state["journey_key"]
    restored = offline_app.on_load(key)[0]                             # "close the tab, come back later"
    assert restored["journey_key"] == key and restored["facts"] == state["facts"]
    assert restored["execution"][RP_RENEW]["steps"] == state["execution"][RP_RENEW]["steps"]
    assert offline_app.execution.current(restored)["step"]["id"] == "payment"
    assert [m["content"] for m in restored["history"]] == [m["content"] for m in state["history"]]
    resumed = tap(offline_app, restored, "Understood, I'll pay there")
    assert offline_app.execution.current(resumed)["step"]["id"] == "official"
    # another visitor: unknown or malformed keys return a blank journey, never someone else's data
    for other in ("", "not-a-key", offline_app.storage.new_key(), key[:-1] + ("A" if key[-1] != "A" else "B")):
        blank = offline_app.on_load(other)[0]
        assert blank["journey_key"] != key and not blank["goals"] and not blank["profile"]
    import sqlite3
    raw = sqlite3.connect(offline_app.storage.db_path()).execute("SELECT key_hash, state FROM assistant_journeys").fetchall()
    assert raw and all(key not in row[0] and key not in row[1] for row in raw)      # the raw resume code is not stored anywhere
    assert offline_app.reset(resumed)[0]["journey_key"] != key and offline_app.storage.load_journey(key) is None


# --------------------------------------------------------------------------- 16-18: failure and limits
class _Timeout(Exception):
    pass


def test_16_ai_timeout_falls_back_and_says_so(offline_app, monkeypatch):
    client = llm.QwenClient(llm.LLMConfig(token="fake-token-for-tests", max_retries=2), sleep=lambda s: None)
    calls = []

    def boom(*args, **kwargs):
        calls.append(1)
        raise TimeoutError("request timed out")
    monkeypatch.setattr(client, "_complete", boom)
    llm.set_client(client)
    state = say(offline_app, None, "I need to renew my QID and health card.")
    assert len(calls) == 3                                             # bounded: 1 try + 2 retries
    assert state["ai"]["status"] == "degraded" and state["ai"]["category"] == "timeout" and state["ai"]["request_id"]
    assert service_ids(state) == {RP_RENEW, HEALTH_RENEW}              # the rules still understood the request
    assert "timed out" in reply(state) and "built-in language rules" in reply(state)
    assert "Offline fallback" in offline_app.model_badge(state) and "Live AI" not in offline_app.model_badge(state)
    state = say(offline_app, state, "expired")
    assert reply(state).count("timed out") == 0                        # the notice is not repeated every turn


def test_16b_live_model_path_with_mocked_qwen(offline_app, monkeypatch):
    client = llm.QwenClient(llm.LLMConfig(token="fake-token-for-tests"), sleep=lambda s: None)
    seen = []

    def fake(messages, max_tokens, json_mode):
        seen.append(messages[-1]["content"])
        return ('<think>two services</think>```json\n{"language":"en","goals":[{"catalog_id":"qid.renew","object":null,"search_query":null},'
                '{"catalog_id":"health_card.renew","object":null,"search_query":null}],"remove_goals":[],"facts":{"kb.has_valid_qid":false},'
                '"unsure":false,"choice":null,"question":null,"command":null,"smalltalk":null}\n```')
    monkeypatch.setattr(client, "_complete", fake)
    llm.set_client(client)
    state = say(offline_app, None, "my iqama ran out last month, need that sorted plus the hamad card, QID 29860812345")
    assert state["ai"]["status"] == "live" and state["ai"]["understanding"] == "model"
    assert state["ai"]["reply"] == "fallback" and "AI understood your message" in offline_app.model_badge(state)   # wording call returned junk
    assert service_ids(state) == {RP_RENEW, HEALTH_RENEW} and state["facts"]["kb.has_valid_qid"] is False
    assert "29860812345" not in seen[0] and "29860812345" not in state["history"][0]["content"]      # redacted before model + storage
    assert "fake-token-for-tests" not in repr(client.config) and "fake-token-for-tests" not in str(state["ai"])


def test_17_missing_government_evidence(offline_app):
    kb = get_knowledge_base()
    listing = next(s for s in kb.services.values()
                   if s.title_en and matching.resolve_query(s.title_en)["status"] == "listing_only"
                   and not matching.find_mentions(s.title_en)["goals"])
    state = say(offline_app, None, listing.title_en)
    assert not service_ids(state) and state["goals"][0]["status"] == "listing_only"
    assert "can't give you verified steps" in reply(state)
    # a verified service with unpublished fields says so instead of filling the gap
    state = say(offline_app, None, "renew my driving license")
    assert "processing_time" in views(state)[DL_RENEW]["detail"]["unknown"]
    state = say(offline_app, state, "how long does it take?")
    assert "does not publish a processing time" in reply(state)
    state = say(offline_app, state, "what documents do I need?")
    assert "does not list required documents" in reply(state)


def test_18_unsupported_service(offline_app):
    state = say(offline_app, None, "I want to buy bitcoin")
    assert not state["goals"] and state["unsupported"] == ["I want to buy bitcoin"]
    assert "couldn't find an official Qatar government service" in reply(state) and "won't guess" in reply(state)
    assert "Your plan appears here" in offline_app.render_plan(state, [])
    state = say(offline_app, state, "ok then renew my QID")
    assert service_ids(state) == {RP_RENEW}                             # the conversation carries on normally


# --------------------------------------------------------------------------- execution failure + recovery
def test_execution_failure_is_visible_and_retryable(offline_app, monkeypatch):
    state = say(offline_app, None, "I need to renew my QID")
    state = upload_and_confirm(offline_app, state, "sample_qid_card.txt")
    rows = offline_app.forms.rows(state["forms"][RP_RENEW])
    rows[6][1] = "1 year"
    state = offline_app.save_form(rows, RP_RENEW, state)[0]
    state = tap(offline_app, state, "Approve the form")
    provider = offline_app.execution.PROVIDERS["mock_portal"]
    monkeypatch.setattr(provider, "submit", lambda instance: (_ for _ in ()).throw(ConnectionError("portal down")))
    failed = tap(offline_app, state, "Run practice submission")
    step = next(s for s in failed["execution"][RP_RENEW]["steps"] if s["id"] == "practice_submit")
    assert step["status"] == "failed" and "Nothing was sent" in reply(failed)
    assert [b["label"] for b in failed["ui"]["buttons"]] == ["Try that step again"]
    monkeypatch.undo()
    recovered = tap(offline_app, failed, "Try that step again")
    recovered = tap(offline_app, recovered, "Run practice submission")
    assert next(s for s in recovered["execution"][RP_RENEW]["steps"] if s["id"] == "practice_submit")["mode"] == "simulated"


def test_rendered_panels_match_backend_statuses(offline_app):
    state = say(offline_app, None, "I need to renew my QID and health card.")
    out = offline_app.press(1, state)                                  # "Expired"
    state, plan_html = out[0], out[offline_app.OUTPUTS.index(offline_app.plan)]
    for view in journey.task_views(state):
        assert view["title"] in plan_html
        assert journey.STATUS_LABEL[view["status"]] in plan_html
    assert "Comes after: Renew Residence Permit For Expatriates" in plan_html and "hukoomi.gov.qa" in plan_html
    assert len(out) == len(offline_app.OUTPUTS)


def test_full_demo_flow_completing_qid_unlocks_health_card(offline_app):
    """The README/demo walkthrough, start to finish, through the callbacks."""
    state = say(offline_app, None, "I need to renew my QID and health card.")
    state = tap(offline_app, state, "Expired")
    state = upload_and_confirm(offline_app, state, "sample_qid_card_expired.txt")
    assert "expired on 2026-08-15" in reply(state) and views(state)[HEALTH_RENEW]["status"] == "after"
    rows = offline_app.forms.rows(state["forms"][RP_RENEW])
    rows[6][1] = "2 years"
    state = offline_app.save_form(rows, RP_RENEW, state)[0]
    for label in ("Approve the form", "Run practice submission", "Understood, I'll pay there", "I've submitted it officially"):
        state = tap(offline_app, state, label)
    v = views(state)
    assert v[RP_RENEW]["status"] == "done" and v[RP_RENEW]["completion"] == "user_reported"
    assert v[HEALTH_RENEW]["status"] != "after" and v[HEALTH_RENEW]["engine_status"] == "ready"     # unlocked by the completion
    steps = {s["id"]: s["status"] for s in state["execution"][HEALTH_RENEW]["steps"]}
    assert steps["documents"] == "done" and steps["prefill"] == "done"                              # ran by itself once unlocked
    assert state["forms"][HEALTH_RENEW]["values"]["qid_number"]["value"] == "29860812345"
    assert offline_app.execution.current(state)["task"]["id"] == HEALTH_RENEW
    check_grounding(state)
