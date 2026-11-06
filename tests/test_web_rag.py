"""Browser-based RAG fallback: triggering, citation accuracy, caching, disagreeing sources, workflow update.

A fake fetcher plays the official portal (sitemap + service pages in the portal's real page format), so
nothing here touches the network."""
import json
import re

import pytest

import conversation
import journey
import llm
import web_rag

PORTAL = "https://hukoomi.gov.qa"
SLUG = "issue-camel-racing-permit"
EN, AR = f"{PORTAL}/en/services/{SLUG}", f"{PORTAL}/ar/services/{SLUG}"
HEALTH = f"{PORTAL}/en/services/request-to-renew-health-card"
ASK = "I need a camel racing permit"


def page(title, provider="Ministry of Sports and Youth", fee="QR 50", steps=("Log in to the portal.", "Enter the camel's microchip number."),
         docs=("QID copy",), lang="en", time=None):
    def section(heading, component, fields):
        return {"componentName": "SingleColumnPlaceHolder", "fields": {"Title": {"value": heading}},
                "placeholders": {"main": [{"componentName": component, "fields": fields}]}}
    main = [section("Service Description", "ServiceDescription",
                    {"SubTitle": {"value": f"{title} lets owners take part in official races."},
                     "ProvidedBy": {"value": provider}, "ServiceFee": {"value": "Paid"}}),
            section("Steps", "Process", {"Steps": [{"value": s} for s in steps]}),
            section("Required Documents", "GroupList", {"content": [{"value": d} for d in docs]})]
    if fee:
        main.append(section("Fees", "TableResolver", {"text": [{"value": "Permit issue"}, {"value": fee}]}))
    if time:
        main.append(section("Processing Time", "Process", {"Steps": [{"value": time}]}))
    data = {"props": {"pageProps": {"layoutData": {"sitecore": {"route": {
        "name": title, "serviceName": title, "itemLanguage": lang, "fields": {}, "placeholders": {"MainPlaceHolder": main}}}}}}}
    return f'<html><body><script id="__NEXT_DATA__" type="application/json">{json.dumps(data)}</script></body></html>'


class FakePortal:
    def __init__(self, pages, slugs=(SLUG, "request-to-renew-health-card")):
        self.pages, self.calls, self.down = dict(pages), [], False
        self.pages[web_rag.SITEMAP_URL] = "<urlset>" + "".join(f"<url><loc>{PORTAL}/en/services/{s}</loc></url>" for s in slugs) + "</urlset>"

    def fetch(self, url):
        self.calls.append(url)
        if self.down:
            return web_rag.Page(url, None, error="TimeoutError")
        if url not in self.pages:
            return web_rag.Page(url, 404, error="http_404")
        return web_rag.Page(url, 200, self.pages[url])

    def page_calls(self):
        return [u for u in self.calls if u != web_rag.SITEMAP_URL]


@pytest.fixture
def portal(offline_app, monkeypatch):
    monkeypatch.setenv("QATARONE_WEB_RAG", "1")
    fake = FakePortal({EN: page("Issue Camel Racing Permit"), AR: page("إصدار تصريح سباق الهجن", lang="ar", fee="50 ر.ق")})
    web_rag.set_fetcher(fake)
    web_rag.set_search(None)
    web_rag.cache_clear()
    yield fake
    web_rag.set_fetcher(None)


def web_goals(state):
    return [g for g in state["goals"] if g.get("status") == "web"]


# --------------------------------------------------------------------------- fallback triggering
def test_local_answer_is_used_and_the_web_is_not_touched(portal):
    state, reply = conversation.handle_message(None, "I need to renew my health card")
    assert state["goals"] and not web_goals(state) and portal.calls == []
    assert web_rag.assess({"status": "resolved"})["sufficient"] and web_rag.assess({"status": "ambiguous"})["sufficient"]
    assert web_rag.assess({"status": "unsupported"}) == {"sufficient": False, "reason": "no_local_match"}
    assert web_rag.assess({"status": "listing_only"})["reason"] == "listing_without_procedure"


def test_local_miss_triggers_official_search_and_updates_the_workflow(portal, offline_app):
    state, reply = conversation.handle_message(None, ASK)
    plan_html = offline_app.render(state)[4]
    assert "Issue Camel Racing Permit" in plan_html and "Retrieved live from the official page" in plan_html and EN in plan_html
    assert portal.calls == [web_rag.SITEMAP_URL, EN, AR]
    goal = web_goals(state)[0]
    assert goal["web"]["id"] == "web:" + SLUG and goal["web"]["verification"] == "web_live"
    assert "wasn't in my saved records" in reply and "official government portal" in reply and "haven't reviewed" in reply
    view = next(v for v in journey.task_views(state) if v["id"] == "web:" + SLUG)                 # it is a real plan task
    assert view["provider"] == "Ministry of Sports and Youth" and view["status"] in ("ready", "waiting_you", "in_progress")
    assert journey.verification_label(view["detail"]).startswith("Retrieved live") and state["pending"]["kind"] == "checkpoint"
    assert [s["id"] for s in state["execution"]["web:" + SLUG]["steps"]] == ["prerequisites", "documents", "official"]
    state, _ = conversation.handle_action(state, "docs_ready", "I have these ready")
    state, done = conversation.handle_action(state, "official_done", "I've submitted it officially")
    view = next(v for v in journey.task_views(state) if v["id"] == "web:" + SLUG)
    assert view["status"] == "done" and view["completion"] == "user_reported"


def test_nothing_found_or_portal_down_is_said_plainly_and_nothing_is_invented(portal):
    state, reply = conversation.handle_message(None, "I need a unicorn grooming voucher")
    assert not state["goals"] and "found no matching service page either" in reply and "won't guess" in reply
    portal.down = True
    web_rag.cache_clear()
    state, reply = conversation.handle_message(None, ASK)
    assert not state["goals"] and "couldn't reach it" in reply and "can't rule out" in reply


def test_switched_off_means_no_requests(portal, monkeypatch):
    monkeypatch.setenv("QATARONE_WEB_RAG", "0")
    state, reply = conversation.handle_message(None, ASK)
    assert portal.calls == [] and not state["goals"] and web_rag.lookup(ASK)["status"] == "disabled"


def test_only_official_domains_are_ever_requested_or_cited(portal):
    assert web_rag.fetch_evidence("https://example.com/en/services/" + SLUG)[0] is None and portal.calls == []
    assert web_rag.OfficialFetcher().fetch("https://evil.example/x").error == "domain_not_allowlisted"
    assert web_rag.OfficialFetcher().fetch("http://hukoomi.gov.qa/en/services/x").error == "domain_not_allowlisted"      # https only
    portal.fetch = lambda url: web_rag.Page("https://evil.example/landing", 200, page("Issue Camel Racing Permit"))  # redirect away
    assert web_rag.fetch_evidence(EN)[0] is None
    index_only = web_rag.lookup("camel racing permit", hint_urls=["https://evil.example/a", "ftp://hukoomi.gov.qa/b"])
    assert index_only["status"] != "found"


# --------------------------------------------------------------------------- citation accuracy
def test_every_cited_fact_comes_from_the_fetched_page_with_its_url(portal):
    state, reply = conversation.handle_message(None, ASK)
    assert set(re.findall(r"\((https://[^)]+)\)", reply)) == {EN}                    # the only link is the page that was read
    source = portal.pages[EN]
    assert "QR 50" in reply and "QR 50" in source and "Ministry of Sports and Youth" in reply
    assert "QID copy" in reply
    detail = web_goals(state)[0]["web"]
    assert all(json.dumps(step)[1:-1] in source for step in detail["steps"]) and all(doc in source for doc in detail["documents"])
    assert detail["page_url"] == EN and conversation.human_date(detail["verified_on"]) in reply
    numbers = set(re.findall(r"\d+", re.sub(r"https://\S+", "", reply)))
    assert numbers <= set(re.findall(r"\d+", source)) | set(re.findall(r"\d+", conversation.human_date(detail["verified_on"])))   # no number from nowhere
    state, answer = conversation.handle_message(state, "what are the steps?")
    assert "1. Log in to the portal. 2. Enter the camel's microchip number." in answer and f"({EN})" in answer


def test_fields_the_page_does_not_publish_stay_empty(portal):
    portal.pages[EN] = page("Issue Camel Racing Permit", fee=None)
    portal.pages[AR] = page("إصدار تصريح سباق الهجن", lang="ar", fee=None)
    state, reply = conversation.handle_message(None, ASK)
    detail = web_goals(state)[0]["web"]
    assert detail["fees"] is None and detail["processing_time"] is None and "Official fee" not in reply
    state, answer = conversation.handle_message(state, "how much does it cost?")
    assert "does not publish a fee" in answer


# --------------------------------------------------------------------------- caching
def test_pages_and_index_are_cached_until_the_ttl_expires(portal, monkeypatch):
    clock = [1_800_000_000.0]
    monkeypatch.setattr(web_rag, "_now", lambda: clock[0])
    first = web_rag.lookup(ASK)["results"][0]
    assert first["cache"] == "miss" and len(portal.calls) == 3
    again = web_rag.lookup(ASK)["results"][0]
    assert again["cache"] == "hit" and len(portal.calls) == 3 and again["retrieved_at"] == first["retrieved_at"]
    state, reply = conversation.handle_message(None, ASK)
    assert f"from the copy retrieved on {conversation.human_date(first['verified_on'])}" in reply and len(portal.calls) == 3
    clock[0] += 25 * 3600                                                        # past the 24 h page TTL, within the 7 d index TTL
    portal.pages[EN] = page("Issue Camel Racing Permit", fee="QR 75")
    portal.pages[AR] = page("إصدار تصريح سباق الهجن", lang="ar", fee="75 ر.ق")
    fresh = web_rag.lookup(ASK)["results"][0]
    assert fresh["cache"] == "miss" and "QR 75" in fresh["fees"] and portal.page_calls()[-2:] == [EN, AR]
    clock[0] += 8 * 24 * 3600
    web_rag.lookup(ASK)
    assert portal.calls.count(web_rag.SITEMAP_URL) == 2


def test_failures_are_cached_briefly_and_a_stale_copy_is_served_when_the_site_is_down(portal, monkeypatch):
    clock = [1_800_000_000.0]
    monkeypatch.setattr(web_rag, "_now", lambda: clock[0])
    web_rag.lookup(ASK)
    clock[0] += 30 * 3600
    portal.down = True
    stale = web_rag.lookup(ASK)["results"][0]
    assert stale["cache"] == "stale" and any("could not be reached" in c for c in stale["caveats"]) and "QR 50" in stale["fees"]
    web_rag.cache_clear()
    assert web_rag.lookup(ASK)["status"] == "unavailable"
    calls = len(portal.calls)
    assert web_rag.lookup(ASK)["status"] == "unavailable" and len(portal.calls) == calls        # negative cache: no hammering
    clock[0] += web_rag.FAILURE_TTL + 1
    portal.down = False
    assert web_rag.lookup(ASK)["status"] == "found"


# --------------------------------------------------------------------------- sources disagree
def test_when_official_pages_disagree_both_are_reported_and_neither_is_chosen(portal):
    portal.pages[AR] = page("إصدار تصريح سباق الهجن", lang="ar", fee="80 ر.ق")
    state, reply = conversation.handle_message(None, ASK)
    detail = web_goals(state)[0]["web"]
    assert detail["fees"] is None and detail["conflicts"][0]["field"] == "fees"
    assert "Official sources disagree on the fee" in reply and "QR 50" in reply and "80" in reply
    assert f"([source]({EN}))" in reply and f"([source]({AR}))" in reply and "confirm the amount with the agency" in reply
    assert "Official fee:" not in reply
    assert any("disagree" in c for c in detail["caveats"])                              # also shown on the plan card
    state, answer = conversation.handle_message(state, "how much is the fee?")
    assert "disagree" in answer and "QR 50" in answer and "80" in answer


def test_agreeing_or_silent_sources_are_not_a_conflict():
    def known(amount):
        return {"status": "known", "items": [{"amount_qar": amount, "description": f"QR {amount}"}]}

    def src(label, fees):
        return {"label": label, "url": EN, "fees": fees, "quote": None}
    assert web_rag.fee_conflict([src("a", known(50)), src("b", known(50))]) is None
    assert web_rag.fee_conflict([src("a", known(50)), src("b", {"status": "unknown", "items": []})]) is None
    conflict = web_rag.fee_conflict([src("a", known(50)), src("b", {"status": "not_applicable", "is_free": True, "items": []})])
    assert [v["label"] for v in conflict["values"]] == ["a", "b"]


def test_coverage_gap_checks_the_live_page_and_reports_a_fee_that_differs_from_the_saved_record(portal):
    portal.pages[HEALTH] = page("Request to Renew Health Card", provider="Hamad Medical Corporation", fee="QR 150",
                                time="Three working days.")
    state, _ = conversation.handle_message(None, "I need to renew my health card")
    assert portal.calls == []                                                   # local answer was enough to plan
    state, answer = conversation.handle_message(state, "how long does it take?")
    assert HEALTH in portal.calls                                               # the saved record has no processing time
    assert "my saved record doesn't include this, so I checked the official page" in answer and "Three working days." in answer
    assert "Official sources disagree on the fee" in answer and "QR 100" in answer and "QR 150" in answer and "my saved record" in answer
    calls = len(portal.calls)
    state, _ = conversation.handle_message(state, "how much does it cost?")     # the saved record covers this: no request
    assert len(portal.calls) == calls
    portal.down = True
    web_rag.cache_clear()
    state, answer = conversation.handle_message(state, "how long does it take?")
    assert conversation.UNREACHABLE_NOTE in answer and "does not publish a processing time" in answer


# --------------------------------------------------------------------------- several matches, and the model
def test_several_equally_good_pages_are_offered_as_a_choice(portal):
    other = "renew-camel-racing-permit"
    portal.pages[f"{PORTAL}/en/services/{other}"] = page("Renew Camel Racing Permit", fee="QR 20")
    portal.pages[web_rag.SITEMAP_URL] = portal.pages[web_rag.SITEMAP_URL].replace("</urlset>", f"<url><loc>{PORTAL}/en/services/{other}</loc></url></urlset>")
    state, reply = conversation.handle_message(None, ASK)
    assert state["pending"]["kind"] == "choice" and "found more than one matching service" in reply
    assert "Issue Camel Racing Permit" in reply and "Renew Camel Racing Permit" in reply and not web_goals(state)
    state, reply = conversation.handle_message(state, "2")
    assert [g["web"]["title"] for g in web_goals(state)] == ["Renew Camel Racing Permit"] and "QR 20" in reply


def test_qwen_words_the_web_answer_but_cannot_change_its_facts_or_citations(portal, monkeypatch):
    understood = ('{"language":"en","goals":[{"catalog_id":null,"object":null,"search_query":"camel racing permit"}],"remove_goals":[],'
                  '"facts":{},"unsure":false,"choice":null,"question":null,"command":null,"smalltalk":null,"route":"service"}')

    def model(rewrite):
        client = llm.QwenClient(llm.LLMConfig(token="fake-token-for-tests"), sleep=lambda s: None)

        def complete(messages, max_tokens, json_mode):
            if messages[0]["content"] == conversation.WRITER_PROMPT:
                return rewrite(json.loads(messages[1]["content"])["DRAFT"])
            return understood
        monkeypatch.setattr(client, "_complete", complete)
        llm.set_client(client)
    model(lambda draft: "Good news, I found it. " + draft)
    state, reply = conversation.handle_message(None, "can I race my camel? need the permit for it")
    assert reply.startswith("Good news") and state["ai"]["reply"] == "model" and f"({EN})" in reply and web_goals(state)
    model(lambda draft: draft.replace("QR 50", "QR 5"))
    state, reply = conversation.handle_message(None, "can I race my camel? need the permit for it")
    assert state["ai"]["reply"] == "fallback" and state["ai"]["reply_reason"] == "numbers_changed" and "QR 50" in reply and f"({EN})" in reply
    model(lambda draft: draft.replace("(link:1)", "(https://hukoomi.gov.qa/en/services/other)"))
    state, reply = conversation.handle_message(None, "can I race my camel? need the permit for it")
    assert state["ai"]["reply_reason"] == "links_changed" and f"({EN})" in reply and "/services/other" not in reply
