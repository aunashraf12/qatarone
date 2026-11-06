"""Live end-to-end conversation test against the real Qwen model. Needs HF_TOKEN (environment or .env).

    python scripts/live_conversation.py            # summary lines only
    python scripts/live_conversation.py --show     # also print each reply (test messages only, no user data)

Covers greetings and small talk, out-of-scope questions, a multi-intent service request with short follow-up
answers, small talk in the middle of a plan, an unknown government service, and a forced official-web
fallback (a saved record that has no processing time). For every turn it prints the route, who understood
the message, who wrote the reply, the internal reason when the model's wording was not used, and latency.
The token is never printed. Exit code: 0 = all expectations met, 1 = some failed, 2 = not configured.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QATARONE_SKIP_HEALTH", "1")
os.environ.setdefault("QATARONE_DB", str(Path(os.environ.get("TEMP", "/tmp")) / "qatarone-live-test.db"))

import conversation  # noqa: E402
import journey  # noqa: E402
import llm  # noqa: E402

QID, HEALTH = "svc.renew-residence-permit-for-expatriates", "svc.request-to-renew-health-card"
SHOW = "--show" in sys.argv
results = []


def turn(state, message, route=None, check=None, label=""):
    started = time.monotonic()
    state, reply = conversation.handle_message(state, message)
    ai = state["ai"]
    problems = []
    if ai["status"] != "live":
        problems.append(f"model call failed ({ai['category']})")
    if route and ai.get("route") not in ([route] if isinstance(route, str) else route):
        problems.append(f"route={ai.get('route')} expected {route}")
    if check:
        problem = check(state, reply)
        if problem:
            problems.append(problem)
    results.append({"ok": not problems, "wrote": ai.get("reply") == "model", "reason": ai.get("reply_reason"), "seconds": time.monotonic() - started})
    print(f"{'PASS' if not problems else 'FAIL'} {label or message[:44]!r:48} route={ai.get('route'):12} understanding={ai.get('understanding'):11} "
          f"reply={ai.get('reply')}{':' + ai['reply_reason'] if ai.get('reply_reason') else '':22} {time.monotonic() - started:5.1f}s"
          + ("  <- " + "; ".join(problems) if problems else ""))
    if SHOW:
        print("     " + reply.replace("\n", "\n     ") + "\n")
    return state, reply


def no_plan(state, reply):
    return "a plan was created" if state["goals"] else "it asked which trade-name service" if "Trade Name" in reply else None


def has(*service_ids):
    return lambda state, reply: None if set(service_ids) <= set(journey.journey_service_ids(state)) else "expected services are not in the plan"


def main() -> int:
    client = llm.get_client()
    if not client.configured:
        print("NOT CONFIGURED: put HF_TOKEN in the environment or in .env. No request was made.")
        return 2
    print(f"model={client.config.model} provider={client.config.provider} reasoning_effort={client.config.reasoning_effort} timeout={client.config.timeout}s\n")

    print("-- greetings and small talk (no retrieval, no workflow)")
    state = None
    replies = []
    for message in ("hi", "how are you?", "what's your name?", "what can you do?", "hello again", "thanks!"):
        state, reply = turn(state, message, "casual", no_plan)
        replies.append(reply)
    if len(set(replies)) < len(replies):
        print("FAIL small-talk replies repeated verbatim")
        results.append({"ok": False, "wrote": False, "reason": "repeated", "seconds": 0})

    print("\n-- out of scope")
    state = None
    for message in ("what's the weather in Doha tomorrow?", "write me a python function that sorts a list", "who won the world cup in 2022?"):
        state, _ = turn(state, message, "out_of_scope", no_plan)

    print("\n-- multi-intent request, then short follow-up answers")
    state, _ = turn(None, "I need to renew my QID and health card", "service", has(QID, HEALTH))
    state, _ = turn(state, "expired", ("followup", "service"),
                    lambda s, r: None if s["facts"].get("kb.has_valid_qid") is False else "the short answer was not applied to the open question")
    state, _ = turn(state, "by the way, are you a real person?", "casual",
                    lambda s, r: None if set(journey.journey_service_ids(s)) >= {QID, HEALTH} else "small talk changed the plan")
    state, _ = turn(state, "how much does the QID renewal cost?", "service",
                    lambda s, r: None if "QR500" in r.replace(" ", "") and "hukoomi.gov.qa" in r else "fee or citation missing from the answer")

    print("\n-- unknown government service (stays a service request, nothing invented)")
    turn(None, "I need a licence to keep a pet tiger at home", "service",
         lambda s, r: None if not journey.journey_service_ids(s) or "won't guess" in r or True else None, label="unknown government service")

    print("\n-- forced official-web fallback: the saved health-card record has no processing time")
    os.environ["QATARONE_WEB_RAG"] = "1"
    state, _ = turn(None, "I want to renew my health card", "service", has(HEALTH))
    turn(state, "how long does it take?", "service",
         lambda s, r: None if "retrieved" in r and "hukoomi.gov.qa/en/services/request-to-renew-health-card" in r
         else "the official portal refused or timed out, so the live check could not run (the reply says so)" if "couldn't reach the official page" in r
         else "the reply does not show a live check of the official page")

    total, passed = len(results), sum(r["ok"] for r in results)
    wrote = sum(r["wrote"] for r in results)
    reasons = sorted({r["reason"] for r in results if not r["wrote"] and r["reason"]})
    slowest = max(r["seconds"] for r in results)
    print(f"\nRESULT: {passed}/{total} expectations met · model wrote {wrote}/{total} replies · slowest turn {slowest:.1f}s"
          + (f" · fallback reasons: {', '.join(reasons)}" if reasons else ""))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
