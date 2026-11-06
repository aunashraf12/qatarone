# Browser-based RAG fallback

The local knowledge base stays the first and preferred source. `web_rag.py` adds a live lookup of official
government pages for the cases where the local answer is not enough.

```
user query
  -> local RAG                 matching.resolve_query (gated KB search)
  -> assessment                web_rag.assess (relevance) / missing field in the saved record (coverage)
  -> official web search       web_rag.OfficialSitemapSearch, only if the assessment says "not enough"
  -> evidence retrieval        web_rag.fetch_evidence: official page, English + Arabic, cited fields
  -> grounded response         conversation.compose_reply drafts from the evidence; Qwen rewords the draft
                               and conversation.check_rewrite discards a rewrite that changes a link,
                               number, service name or quoted text
  -> updated workflow          the service joins the plan as a task marked "Retrieved live"
```

## When the fallback triggers

| Situation | Trigger | What happens |
|---|---|---|
| No local service matches the request (`unsupported`) | relevance | Official index is searched; a matching page becomes a plan task |
| Only a catalogue listing exists locally (`listing_only`) | relevance | The listing's official URL and the index are tried |
| The user asks about fees, time, documents or steps and the saved record has no value | coverage | The service's own official page is fetched live |
| Local match is clear or ambiguous | none | No request is made |

If the page found live is one the knowledge base already holds as a reviewed record, the reviewed record is
used (it carries reviewed prerequisites) and the live page is only compared with it.

## Search without sending the query anywhere

The default provider downloads the official portal's public sitemap (cached for 7 days) and matches the
query against service page names on this machine, with the same 0.7 word-coverage gate as local search.
The user's words are never sent to a search engine; only the chosen official pages are requested.
`web_rag.set_search()` accepts another provider with the same `search(query, limit)` contract.
The sitemap is English, so Arabic-only queries rarely match it.

## Evidence and citations

Pages are parsed with the parsers that built the knowledge base (`knowledge_base/hukoomi.py`,
`knowledge_base/enrich.py`). Every statement drawn from a live page is followed by that page's URL and its
retrieval date. A field the page does not publish stays empty and the reply says it is not published.
Live tasks are labelled "Retrieved live from the official page · not yet reviewed"; no prerequisite is
inferred for them.

## When sources disagree

Fee amounts are compared between the English page, the Arabic page and, on the coverage path, the saved
record. If two sources state different amounts, the task's fee is left empty and the reply and the plan
card state each amount with its source link and tell the user to confirm with the agency. Nothing picks a
winner. A source that states no amount is not treated as disagreeing.

## Caching and failure

SQLite table `web_cache` in the `QATARONE_DB` file: extracted fields only, never raw HTML.

| Entry | Lifetime |
|---|---|
| Service page | `QATARONE_WEB_TTL_HOURS` (default 24) |
| Sitemap | 7 days |
| Failed request | 15 minutes (prevents hammering a failing site) |

If the site cannot be reached and an older good copy exists, the copy is served and labelled with its
retrieval date. If nothing can be read the reply says the portal could not be reached; it does not claim
the service does not exist.

## Safety limits

* HTTPS and `knowledge_base.crawler.ALLOWED_DOMAINS` only, checked before the request and after redirects.
* robots.txt respected, one request at a time, one second between requests to a host, GET only, no cookies.
* At most three candidate pages per query. `QATARONE_WEB_RAG=0` disables all requests.
* Document contents and ID numbers are never part of a request.

## Tests

`tests/test_web_rag.py` runs the whole pipeline against a fake portal (no network): triggering, workflow
update, citation accuracy, TTL / negative / stale caching, English-Arabic and saved-record-vs-live fee
disagreements, several matches, allow-list enforcement, and the Qwen rewrite guard.
