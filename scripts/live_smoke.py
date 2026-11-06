"""Live smoke test for the real Qwen inference path. Needs HF_TOKEN; costs a handful of tokens.

    python scripts/live_smoke.py

Prints provider, model, status, latency, error category and request id for a health check and for a few
real extraction calls, then checks the extracted goals. Message contents and the token are never printed.
Exit code 0 = all checks passed, 1 = a check failed, 2 = not configured (nothing was called).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QATARONE_SKIP_HEALTH", "1")

import conversation  # noqa: E402
import journey  # noqa: E402
import llm  # noqa: E402

CASES = [
    ("I need to renew my QID and health card.", {"svc.renew-residence-permit-for-expatriates", "svc.request-to-renew-health-card"}),
    ("أبغى أجدد رخصة القيادة واستمارة السيارة", {"svc.request-to-renew-driving-license", "svc.request-to-renew-vehicle-registration"}),
    # "sort out the istimara" does not say renew/register/transfer: resolving it OR asking which is correct.
    ("my iqama ran out last month and I also have to sort out the car's istimara", {"svc.renew-residence-permit-for-expatriates",
                                                                                 "svc.request-to-renew-vehicle-registration"}),
]
MAY_ASK = {"svc.request-to-renew-vehicle-registration"}


def main() -> int:
    client = llm.get_client()
    if not client.configured:
        print("NOT CONFIGURED: set HF_TOKEN (and optionally HF_MODEL / HF_PROVIDER). No request was made.")
        return 2
    health = client.health_check()
    print("health", json.dumps(health.public()))
    if not health.ok:
        print("FAIL:", health.user_message)
        return 1
    failed = 0
    for i, (message, expected) in enumerate(CASES, 1):
        state, _ = conversation.handle_message(None, message)
        got = set(journey.journey_service_ids(state))
        asked = any(g.get("status") == "ambiguous" for g in state["goals"])
        ok = state["ai"]["status"] == "live" and (got == expected or (asked and expected - got <= MAY_ASK and got <= expected))
        failed += not ok
        print(f"case {i}", "PASS" if ok else "FAIL", json.dumps(state["ai"]), "services_matched=%d/%d" % (len(got & expected), len(expected)), "asked_to_clarify=%s" % asked)
    print("RESULT:", "all live checks passed" if not failed else f"{failed} live check(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
