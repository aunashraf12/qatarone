"""Live diagnosis of Qwen reply generation. Needs HF_TOKEN (environment or .env). Uses test messages only.

    python scripts/diagnose_generation.py

For a set of realistic drafts it calls the live model with the writer prompt under several settings and
prints, per call: status, error category, HTTP status, latency, finish reason, output length, whether the
answer contained a reasoning block, and the rewrite guard's verdict. The token is never printed.
Exit code 2 = not configured (nothing was called).
"""
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QATARONE_SKIP_HEALTH", "1")
os.environ["QATARONE_WEB_RAG"] = "0"

import conversation  # noqa: E402
import llm  # noqa: E402

MESSAGES = ["hi", "I need to renew my health card", "I need to renew my QID and health card", "I'm moving to a new home"]


def drafts():
    """Grounded drafts exactly as the app composes them (model switched off while composing)."""
    os.environ["QATARONE_OFFLINE"] = "1"
    llm.set_client(None)
    out = []
    for message in MESSAGES:
        state, reply = conversation.handle_message(None, message)
        out.append((message, state["lang"], reply))
    os.environ["QATARONE_OFFLINE"] = "0"
    llm.set_client(None)
    return out


def main() -> int:
    items = drafts()
    client = llm.get_client()
    if not client.configured:
        print("NOT CONFIGURED: put HF_TOKEN in the environment or in .env. No request was made.")
        return 2
    cfg = client.config
    print(f"model={cfg.model} provider={cfg.provider} timeout={cfg.timeout}s max_tokens={cfg.max_tokens} extra_body={'set' if cfg.extra_body else 'none'}")
    health = client.health_check()
    print("health:", json.dumps(health.public()))
    if not health.ok:
        return 1
    verbose = "--show" in sys.argv
    for message, lang, draft in items:
        payload = json.dumps({"LANGUAGE": lang, "MESSAGE": message, "DRAFT": draft}, ensure_ascii=False)
        chat = [{"role": "system", "content": conversation.WRITER_PROMPT}, {"role": "user", "content": payload}]
        print(f"\n== message={message!r} draft_chars={len(draft)}")
        for label, timeout, max_tokens in (("app settings", cfg.timeout, cfg.max_tokens), ("90s timeout", 90.0, cfg.max_tokens),
                                           ("90s, 4000 tokens", 90.0, 4000)):
            client.config.timeout, client._client = timeout, None
            started = time.monotonic()
            result = client.chat(chat, max_tokens=max_tokens, max_retries=0)
            raw = result.text or ""
            text = re.sub(r"(?s)<think>.*?</think>", "", raw).strip()
            verdict = conversation.check_rewrite(draft, text) if result.ok else "-"
            print(f"  [{label}] status={result.status} category={result.category} http={result.http_status} "
                  f"latency_s={time.monotonic() - started:.1f} finish={result.finish_reason} output_chars={len(raw)} "
                  f"think_block={'<think>' in raw} guard={verdict or 'accepted'}")
            if verbose and result.ok:
                print("  ---- model text ----\n  " + text.replace("\n", "\n  ") + "\n  --------------------")
            if result.ok and not verdict:
                break
        client.config.timeout, client._client = cfg.timeout, None
    return 0


if __name__ == "__main__":
    sys.exit(main())
