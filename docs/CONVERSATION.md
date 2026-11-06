# Conversational pipeline: routing, generation, and what the status badge means

## Routing

`conversation.understand()` asks Qwen for one JSON object per message (goals, facts, question, command,
small-talk kind and a `route`) and merges it with the built-in rules. `_route_of()` makes the final call;
concrete extracted content always outranks a label.

| Route | Example | What runs |
|---|---|---|
| `casual` | "hi", "who are you?", "thanks" | `converse()`: one short model reply. No retrieval, no workflow change. |
| `out_of_scope` | "what's the weather?", "write me a script" | `converse()`: a short, kind refusal that says what the assistant can do. |
| `followup` | "expired", "yes", "the second one" | Workflow update for the open question, then a grounded reply. |
| `service` | "renew my QID and health card", "how much is it?" | Local RAG -> official web fallback -> grounded draft -> model wording. |

A request for a government service that is not recognised is still `service`; it goes through retrieval and
ends in "I couldn't find it, so I won't guess". Small talk in the middle of a plan leaves the plan untouched,
and an open question is repeated after the reply.

The model sees the last six turns (already redacted) and the text of the open question, so short answers are
understood in context. Casual replies also receive the recent turns so they do not repeat themselves.

## Why generation used to fail (measured against the live model)

`scripts/diagnose_generation.py` reproduces this.

1. **Hidden reasoning consumed the token budget.** `Qwen/Qwen3.8-27B` is a reasoning model. With reasoning on,
   a rewrite spent roughly 1,000 of its 1,500 tokens thinking, so answers came back empty or cut off
   (`finish_reason=length`, zero characters).
2. **Latency exceeded the timeout.** The same calls took 6 to 90 seconds against a 25-second limit, and the
   wording call had no retry. This is the "model did not respond for the wording" message.
3. **The rewrite guard rejected good answers.** It demanded every bold label, every number and every quoted
   title verbatim, so "three services" for "3 services", a dropped goal label, or a comma inside a quoted
   title all failed. It also had to reject one real defect: the model sometimes mangled a URL.

## What changed

* `HF_REASONING_EFFORT=none` is sent by default (`extra_body.reasoning_effort`). Calls now take 1 to 5
  seconds. If a provider rejects the option it is dropped and remembered. Short calls use a 12-second
  per-attempt limit with a retry, so one hung request no longer holds the user for the full timeout.
* The model never sees a URL. Links are sent as `(link:1)` and restored afterwards (`mask_links`).
* The guard (`check_rewrite`) now checks what matters: every link reference kept and no other address; no
  number introduced; every money amount and multi-digit number kept; official service names kept where the
  draft introduces them with a citation; quoted official text kept word for word. Counts may be spelled
  out and list numbering is ignored.
* A rejected rewrite gets one repair attempt in which the model is told what was wrong.
* Notes about the answer itself (a live check failed; the retrieval date of a live page) are kept out of
  the rewording and re-attached verbatim, so they cannot be dropped.
* Casual replies are free-form but checked by `check_chat`: no links, money amounts, durations or
  identifiers.

## Fallbacks

* Service and follow-up turns fall back to the grounded draft: specific to the turn and fully cited.
* Casual and out-of-scope turns fall back to short built-in replies chosen by kind (greeting, thanks,
  identity, capability, wellbeing, farewell, out of scope) and rotated so they do not repeat.
* If understanding itself fails, the built-in rules are used and no second model call is attempted.

## Status badge

Three facts are tracked separately in `state["ai"]`: `status` (connectivity), `understanding`
(`model`, `model+rules`, `rules`, `none`) and `reply` (`model` or `fallback`, with an internal
`reply_reason`).

| Badge | Meaning |
|---|---|
| Live AI | The model understood the message and wrote the reply |
| AI understood your message | The model understood; the reply uses the standard wording |
| AI wrote this reply | Built-in rules understood; the model wrote the reply |
| Built-in rules used for this reply | The model is connected but contributed nothing to this turn |
| AI connected | The reply came from a button or upload |
| Offline fallback | The model call failed; a plain reason is shown |
| Offline mode | No token configured |

Failure reasons (`timeout`, `numbers_changed`, ...) are never shown to users. They are logged as
`turn request_id=... route=... understanding=... reply=... reason=...`, with no message content and no token.

## Configuration

`HF_TOKEN` can live in a gitignored `.env` file next to `app.py` (`envfile.py`); real environment variables
win. See `.env.example` for `HF_REASONING_EFFORT`, `HF_TIMEOUT`, `QATARONE_AI_REPLIES`.

## Tests

* `tests/test_model_replies.py`: routing, guard, repair, fallbacks, labels, with a mocked model.
* `python scripts/live_conversation.py [--show]`: the same scenarios against the real model, including a
  forced official-web fallback. Needs `HF_TOKEN`.
* `python scripts/diagnose_generation.py`: raw generation diagnostics.
