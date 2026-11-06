# Document readiness and form assistance (Feature 5)

Lets a user upload documents for their journey, review what was read, confirm it, and see which
published document requirements are met. Confirmed details feed the journey engine and a mock
"preparation sheet". Everything runs locally in the Gradio app.

## Flow

```
upload (PDF/PNG/JPEG/DOCX/TXT) ─► DocumentStore (validated bytes, random ID)
  ─► parse (PDF text layer / local OCR / DOCX / TXT, with page+line)
  ─► extract (document type + labelled fields, confidence, provenance)
  ─► user reviews, corrects, confirms ─► readiness + engine facts ─► graph recalculation
  ─► preparation sheet (prefilled from confirmed values only) ─► reviewed download
```

| Module | Role |
| --- | --- |
| `docintel/storage.py` | Private temp store: magic-byte type check, 5 MB limit, random 128-bit IDs, no user filenames in paths, deletion, 1-hour cleanup |
| `docintel/vision.py` | `VisionProvider` protocol (`remote` flag), local `TesseractProvider`, honest `UnavailableProvider` |
| `docintel/parse.py` | Page/line text with provenance, reusing `document_upload`'s limits and guards |
| `docintel/extract.py` | Document types (from the KB's `readiness_fields` and state nodes) and labelled field extraction |
| `docintel/readiness.py` | KB document requirements per task, `present / missing / needs_review / not_applicable`, facts from confirmed documents |
| `docintel/forms.py` | Schema-driven preparation sheets, prefill, HTML export |
| `docintel/pipeline.py`, `docintel/ui.py` | Ingest/confirm/delete and the Gradio callbacks |

The earlier document-upload feature (`document_upload.py`: text preview and "Use reviewed text") is
integrated unchanged and still works alongside this.

## Rules that keep it honest

* **No guessing.** Values are read only next to an explicit label ("Expiry date: …"). Unlabelled
  dates or names are left missing. Day/month ambiguity and low OCR confidence are marked *uncertain*.
* **Stamps are not proof.** `attested` and photo specifications are never inferred; the user confirms
  them.
* **Identity numbers are never stored.** QID, passport, licence and CR numbers and salary amounts are
  recorded only as "present (hidden)". They never appear in state, exports or logs, and preparation
  sheets never prefill them.
* **Only confirmed details count.** Unconfirmed extractions never change facts. A confirmed document
  sets a KB fact (e.g. a valid QID → `kb.has_valid_qid`) only if its expiry date is known. Expired
  means *no*; deleting or unconfirming withdraws the fact. The engine then recalculates statuses.
* **Readiness is guidance.** Every KB document requirement is *source-extracted, not reviewed*, so
  readiness never blocks a task, and "present" means "you supplied a matching document", not
  "authentic". Duplicate requirement names (e.g. "QID", "QID copy" and their Arabic forms) are grouped.
* **No official forms are invented.** The KB has no verified form-field definitions, so every sheet
  is a QatarOne *preparation sheet* built from published requirements and readiness fields, marked
  **"MOCK, NOT AN OFFICIAL GOVERNMENT FORM"**. Download requires ticking "I have reviewed this".
* **No remote processing without consent.** Remote vision providers are refused unless consent is
  given for that document. No provider sends data anywhere today.

## OCR

No OCR engine is bundled. If Tesseract is installed (on `PATH` or via `TESSERACT_CMD`, with `eng` and
`ara` data), images are OCR'd locally. Otherwise images and scanned PDFs are marked
*needs review* and the user enters the details. Scanned PDFs are not OCR'd (no page renderer is
installed); upload page photos instead.

## Try it

1. `python app.py`, then type *I need to renew my QID and health card*.
2. "Document readiness" shows the QID as **Missing**.
3. Open **Add a document**, upload a synthetic QID PDF, review the table (edit the *Value* column),
   choose the type if needed, and click **Confirm these details**.
4. Readiness changes to **Present**, the chat notes the update, and the QID question is no longer asked.
5. Open **Preparation sheet**, preview it, tick the review box and create the download.

## Tests

`python -m pytest -q tests/test_document_intelligence.py` (synthetic documents only): unsafe names and
paths, type/extension mismatch, oversize and empty files, malformed PDF/PNG, provenance, hidden
numbers, OCR via a local test double, remote-provider consent, unlabelled values, attestation,
corrections, the readiness lifecycle, unreadable documents, graph recalculation
(valid QID → blocker cleared, expired QID → task blocked, deletion → fact withdrawn), forms, logging,
and the full acceptance flow through the app callbacks.

## Limitations

* Rule-based extraction covers common English/Arabic labels only; unusual layouts need manual entry.
* No OCR without a local Tesseract install; no scanned-PDF OCR.
* Documents and confirmed details live in the browser session (and temp files) only; persistence is
  Feature 6.
