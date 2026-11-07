# Document pipeline: upload → OCR → fields → review → official PDF

This is the contract between the modules. Each module is owned by one workstream; keep the signatures stable.

```
chat composer / Documents tab  ──►  ocr.read_document()  ──►  extraction.extract_fields()
        (app.py)                       (ocr.py)                    (extraction.py)
                                                                        │
            documents.ingest()/confirm()  ◄─────────────────────────────┘
            (documents.py: record shape, profile + facts)
                     │
            forms.py / pdf_forms.py  ──►  filled official PDF + PNG previews  ──►  Form tab download
```

## 1. `ocr.py` — reading files (owner: OCR workstream)

```python
@dataclass
class OcrLine:
    text: str
    confidence: float            # 0..1 (1.0 for text-layer lines)
    page: int                    # 1-based
    bbox: tuple[float, float, float, float] | None   # x0,y0,x1,y1 in page pixels/points

@dataclass
class OcrResult:
    text: str                    # full text, lines joined with "\n", pages separated by "\f"
    lines: list[OcrLine]
    confidence: float            # mean line confidence, 0..1
    provider: str                # "text_layer" | "rapidocr" | "docai" | "tesseract" | "none"
    method: str                  # "text_layer" | "ocr" | "mixed" | "none"
    pages: int
    problem: str | None          # user-facing, plain English, no file contents
    language_hint: str           # "en" | "ar" | "mixed" | "unknown"
    notes: list[str] = []        # user-facing hints that are not failures (Arabic unreliable locally,
                                 # cloud reader skipped without consent, only first N pages read)

def read_document(path: str | Path, *, consent_remote: bool = False, max_pages: int = 10) -> OcrResult
def providers_status() -> list[dict]     # [{"name","available","remote","note"}]
def get_provider() / set_provider(provider_or_None)   # tests inject fakes
```

* Accepts `.pdf .png .jpg .jpeg .webp .txt .md .csv .json`. Anything else → `problem="Unsupported file type"`.
* Size limit 15 MB; corrupted PDF → `problem` set, never an exception. Never log text, numbers or file names.
* PDF: PyMuPDF; a page with `< 20` characters of text layer and at least one image is rasterised at 200 dpi and OCR'd.
* Images: EXIF orientation applied; RapidOCR with angle classifier; if mean confidence `< 0.8` or fewer than 3 lines, retry at 90/180/270 and keep the best.
* Providers: `RapidOcrProvider` (default, local), `DocumentAIProvider` (remote; only when `DOCAI_PROJECT`, `DOCAI_LOCATION`, `DOCAI_PROCESSOR` and credentials exist; used only when `consent_remote=True`), `TesseractProvider` (local, optional). `QATARONE_OCR=auto|rapidocr|docai|tesseract|off`.
* Arabic: bundled RapidOCR cannot read Arabic words (digits are fine). `language_hint="ar"` + local provider → `problem` explains that Arabic text needs the cloud provider or manual entry.

## 2. `extraction.py` — typed fields with evidence (owner: extraction workstream)

```python
@dataclass
class ExtractedField:
    field: str          # canonical id, see list
    label: str          # English label for the UI
    value: str          # normalised (dates ISO yyyy-mm-dd, digits only for numbers)
    confidence: float   # 0..1
    status: str         # "extracted" (confident) | "uncertain" (needs review)
    page: int | None
    bbox: tuple | None
    snippet: str        # ≤ 80 chars of source text proving the value
    rule: str           # "regex" | "label" | "model"

@dataclass
class ExtractionResult:
    doc_type: str | None          # see DOC_TYPES
    type_confidence: float
    fields: list[ExtractedField]
    notes: list[str]              # user-facing warnings

DOC_TYPES = ["qid_card", "passport", "health_card", "driving_license", "vehicle_registration",
             "vehicle_insurance", "lease_contract", "utility_bill", "unknown"]

CANONICAL_FIELDS = {  # id: (label, kind)
  "full_name": ("Full name", "text"), "qid_number": ("QID number", "qid"), "expiry_date": ("Expiry date", "date"),
  "date_of_birth": ("Date of birth", "date"), "nationality": ("Nationality", "text"),
  "passport_number": ("Passport number", "text"), "licence_number": ("Licence number", "text"),
  "plate_number": ("Plate number", "text"), "policy_number": ("Policy number", "text"),
  "building_number": ("Building number", "digits"), "zone": ("Zone", "digits"), "street": ("Street", "digits"),
  "unit_number": ("Unit number", "text"), "electricity_number": ("Electricity number", "digits"),
  "mobile": ("Mobile number", "phone"), "landline": ("Landline", "phone"), "email": ("Email", "email"),
  "po_box": ("P.O. Box", "digits"), "employer_name": ("Employer name", "text"),
  "establishment_number": ("Establishment number", "digits"), "property_address": ("Property address", "text"),
}

def extract_fields(ocr: "OcrResult", *, doc_type_hint: str | None = None,
                   wanted: list[str] | None = None, use_model: bool = True) -> ExtractionResult
```

* Deterministic first: label/value lines (EN + AR labels), whitespace-insensitive regexes (QID = 11 digits starting 2/3; Qatar mobile = 8 digits starting 3/5/6/7; zone 1–3 digits, building 1–4 digits, street 1–4 digits, electricity number 6–9 digits; email; dates day-first and ISO).
* Model second (only when `use_model` and `llm.get_client().configured`): JSON-mode call for *interpretation* of ambiguous labels. **A model value is kept only if its digits/characters appear in the OCR text**; otherwise it is dropped. Model never sets `status="extracted"` on its own — anything model-sourced is `uncertain`.
* Values from OCR with line confidence `< 0.9` are `uncertain`. Never invent fields.

## 3. `documents.py` record (owner: integration workstream)

Existing shape stays: `{id, filename, type, type_label, status: needs_review|unreadable|unrecognised|confirmed, problem, uploaded_at, read_by, confidence, fields:[{field,label,value,confidence,flag,source,snippet,page}]}`. `confirm()` writes `state["profile"][field] = {value, source, doc_id, confirmed: True}` and the `kb.has_valid_*` facts as today.

## 4. `pdf_forms.py` — official PDF templates (owner: form workstream)

```python
@dataclass
class FormField:
    id: str              # canonical field id (section 2) or form-specific id
    label: str
    kind: str            # text | digits | date | radio | email | phone
    required: bool
    widgets: list[str]   # PDF widget names; several for per-character boxes
    maxlen: int | None
    options: dict[str, str] | None   # radio: value -> widget on-state/name
    profile_key: str | None          # which confirmed profile value prefills it
    question: str                    # plain-English question to ask when missing

@dataclass
class FormTemplate:
    id: str                       # "moi.national_address_individuals"
    title: str
    service_ids: list[str]        # ["svc.request-to-add-or-update-national-address-for-individuals"]
    pdf_path: Path
    fields: list[FormField]
    source_url: str
    leave_empty: list[str]        # ["signature"]

@dataclass
class FilledForm:
    pdf_path: str
    preview_paths: list[str]      # one PNG per page, 110 dpi
    values_used: dict[str, str]
    warnings: list[str]

TEMPLATES: dict[str, FormTemplate]
def template_for_service(service_id: str) -> FormTemplate | None
def validate(template: FormTemplate, values: dict[str, str]) -> dict[str, str]   # field id -> problem
def fill(template_id: str, values: dict[str, str], out_dir: str | Path | None = None) -> FilledForm
def read_back(pdf_path) -> dict[str, str]     # widget values, for tests
```

* Fill by widget `field_name`; radios via `on_state()`; dates split into DD/MM/YYYY widgets; the 11-digit QID into widgets `2`..`12`; establishment number into `22`..`29`. Text longer than a widget is shrunk via `text_fontsize` (min 7 pt); if it still does not fit, a warning is returned, never clipped silently.
* Signature and date-signed are left for the applicant. No stamps, seals or approvals.
* Output goes to a private per-call temp directory under `tempfile.gettempdir()/tayseer_forms/<random>/`; file name `national_address_individuals_<yyyymmdd>.pdf`. Nothing is logged.

## 5. Integration (owner: integration workstream)

* Composer: `gr.MultimodalTextbox(sources=["upload"], file_types=["image", ".pdf", ".txt"], file_count="multiple")`; pasted or dropped images appear in the chat as the user's message and go through `documents.ingest`.
* Explicit consent toggle for the cloud OCR provider; default off; stored in `state["ui"]["consent_remote"]`.
* New pending kind `{"kind": "form_field", "form_id", "field_id"}` so the assistant asks for exactly the missing required fields of the active form, one at a time, and accepts free-text answers (validated by `pdf_forms.validate`).
* The Form tab shows status per field (confirmed / extracted — needs review / missing / conflicting), lets the user edit, **Generate official PDF** → preview PNGs + `gr.DownloadButton` with the real filled PDF; the plan's prefill/review step links to it. Generating a form never completes a task.
* Privacy: raw QID digits are masked in SQLite (`profile` stores the value needed for the form only while the journey is active; `documents[].fields` values for `qid`-kind fields are stored masked `XXXXXXX1234` after confirmation, the unmasked value lives only in `profile`). No file bytes persisted. Uploaded files are removed after ingestion.
