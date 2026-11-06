# App knowledge-base integration

The reviewed `feature/gov-services-knowledge-base` branch is merged. Its data
validation and 44 KB tests pass. Review also identified limitations retained
in the app: AI review is not expert approval; stale services are excluded from
live discovery; conflicting and unknown fields are shown rather than guessed.

## Gradio search and action plans

`knowledge.search_services` now calls `knowledge_base.adapter.search_app_records`
using a single cached `KnowledgeBase`. Search uses the current, source-extracted
or reviewed English/Arabic records. The four existing curated records keep their
IDs; PHCC searches prefer their direct-agency guidance. The three existing
guided journeys retain their conditional rules.

For other goals, type e.g. **renew driving license**, then reply **1**, **2** or
**3** to select a search match. Search rank never automatically establishes the
user's goal. The selected record feeds `workflows.make_plan`, displaying published
requirements, reviewed prerequisite guidance, conflicts, unknown fields and
official links. `service: svc.request-to-renew-driving-license` also selects a
record explicitly. This flow works without HF inference. The app's existing
five-value agent and step-record contracts are preserved.

The adapter falls back to the HTTPS official service page when a legacy
application URL uses HTTP, credentials or a nonstandard port. Original URLs
remain in provenance. This filtering does not certify an application URL's
liveness. Records without a safe source URL are excluded from live search.

## Journey API

Install `requirements.txt` and `requirements-api.txt`, then run:

```sh
uvicorn api_server.main:app --port 8000
```

Strict/default mode now uses `journey_engine.knowledge_provider.knowledge_catalog`,
not synthetic fixtures. It exposes 2,075 current service tasks (2,071 KB records
plus four scoped legacy records). Each has a stable `service_<hash>` goal ID.

1. `GET /api/v1/services/search?q=renew%20driving%20license`
2. Let the user choose a result; pass its `intent_id` to
   `POST /api/v1/journeys/plan` as `{"intents": ["service_<hash>"]}`.
3. Use existing graph questions and `/journeys/transition` actions for explicit
   user facts and completion tracking. Task IDs stay the canonical service IDs.

Named housing, residency, vehicle and PHCC goals are backed by selected official
records. Family residence sponsorship remains unsupported: the family visit
visa page is not a substitute. Custom `QATARONE_CATALOG_PATH` still takes
precedence. `QATARONE_DEMO_MODE=true` and the standalone engine demo explicitly
retain synthetic fixtures for development.

Only unconditional `required_prerequisite` state edges that are reviewed,
blocking and carry exact quotes found in stored evidence may enforce a boolean
question. Free-text conditions and pattern-mined edges remain advisory. No
automatic choice of a state-producing service is turned into a mandatory step.
Unknown requirements, source conflicts and review caveats are included in task
descriptions and provenance. `ready` means no enforced prerequisite remains,
not agency eligibility or approval.

The React frontend can call the search endpoint and submit selected goals using
the existing graph response contract. Dashboard work in progress is not changed
by this integration.

## Checks

Run `python -m pytest -q`. The integration tests exercise real committed EN/AR
search, service selection, cited plans, conflicts, HTTPS fallback, strict rule
gating, API planning/completion, and missing-prerequisite questions offline.
