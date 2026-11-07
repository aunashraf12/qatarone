"""Official PDF form filling (AcroForm templates) for Tayseer.

Templates are described by a schema JSON next to the PDF in ``data/forms/templates/``
(``<name>.schema.json``).  The schema is the single source of truth for widget names,
field kinds, required rules and the plain-English questions the assistant asks when a
value is missing.  This module never hard-codes widget names.

Contract: docs/DOCUMENT_PIPELINE.md section 4.

Privacy: values are never logged.  Output goes to a private per-call directory under
``tempfile.gettempdir()/tayseer_forms/<random>/``.  Signatures are never written.
"""
from __future__ import annotations

import json
import re
import secrets
import tempfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pymupdf

TEMPLATE_DIR = Path(__file__).resolve().parent / "data" / "forms" / "templates"
PREVIEW_DPI = 110
MIN_FONT_SIZE = 7.0
DEFAULT_FONT_SIZE = 12.0
TEXT_PADDING_PT = 4.0

_ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_BASE14 = {"helv", "heit", "cour", "tiro", "tibo", "tiit", "tibi", "symb", "zadb"}


class FormValidationError(ValueError):
    """Raised by ``fill`` when required values are missing or invalid."""

    def __init__(self, problems: dict[str, str]):
        self.problems = dict(problems)
        super().__init__("; ".join(f"{k}: {v}" for k, v in self.problems.items()))


@dataclass
class FormField:
    id: str
    label: str
    kind: str                        # text | digits | date | radio | email | phone | qid
    required: bool
    widgets: list[str]               # PDF widget names; several for per-character boxes
    maxlen: int | None
    options: dict[str, str] | None   # radio: value -> widget on-state
    profile_key: str | None
    question: str
    required_if: dict[str, str] | None = None   # required when another field has this value
    default_from: str | None = None             # copy another field's value when absent
    default: str | None = None                  # "today" for dates
    date_parts: list[str] | None = None         # per-widget parts for kind=date
    international: bool = False                 # phone: allow country code, 6-15 digits
    option_labels: dict[str, str] | None = None
    note: str | None = None                     # optional field: shown on the Form tab while it is empty

    def is_required(self, values: dict[str, str]) -> bool:
        if self.required:
            return True
        if self.required_if:
            return all((values.get(k) or "") == v for k, v in self.required_if.items())
        return False


@dataclass
class FormTemplate:
    id: str
    title: str
    service_ids: list[str]
    pdf_path: Path
    fields: list[FormField]
    source_url: str
    leave_empty: list[str]
    output_basename: str = "form"
    non_widget_areas: dict = field(default_factory=dict)
    script: str = "latin"

    def field_by_id(self, field_id: str) -> FormField | None:
        for f in self.fields:
            if f.id == field_id:
                return f
        return None

    def required_fields(self, values: dict[str, str]) -> list[FormField]:
        return [f for f in self.fields if f.is_required(values)]

    def missing_fields(self, values: dict[str, str]) -> list[FormField]:
        """Required fields with no value yet, in form order (for the assistant to ask one at a time)."""
        return [f for f in self.required_fields(values) if not (values.get(f.id) or "").strip()]


@dataclass
class FilledForm:
    pdf_path: str
    preview_paths: list[str]
    values_used: dict[str, str]
    warnings: list[str]


# ----------------------------------------------------------------------------- loading

def _load_template(schema_path: Path) -> FormTemplate:
    data = json.loads(schema_path.read_text(encoding="utf-8"))
    fields = []
    for raw in data["fields"]:
        fields.append(FormField(
            id=raw["id"],
            label=raw.get("label", raw["id"]),
            kind=raw.get("kind", "text"),
            required=bool(raw.get("required", False)),
            widgets=[str(w) for w in raw.get("widgets", [])],
            maxlen=raw.get("maxlen"),
            options=raw.get("options"),
            profile_key=raw.get("profile_key"),
            question=raw.get("question", f"What is your {raw.get('label', raw['id']).lower()}?"),
            required_if=raw.get("required_if"),
            default_from=raw.get("default_from"),
            default=raw.get("default"),
            date_parts=raw.get("date_parts"),
            international=bool(raw.get("international", False)),
            option_labels=raw.get("option_labels"),
            note=raw.get("note"),
        ))
    return FormTemplate(
        id=data["id"],
        title=data.get("title", data["id"]),
        service_ids=list(data.get("service_ids", [])),
        pdf_path=schema_path.parent / data["pdf"],
        fields=fields,
        source_url=data.get("source_url", ""),
        leave_empty=list(data.get("leave_empty", [])),
        output_basename=data.get("output_basename", schema_path.stem.replace(".schema", "")),
        non_widget_areas=data.get("non_widget_areas", {}),
        script=data.get("script", "latin"),
    )


def load_templates(template_dir: Path = TEMPLATE_DIR) -> dict[str, FormTemplate]:
    templates: dict[str, FormTemplate] = {}
    for schema_path in sorted(template_dir.glob("*.schema.json")):
        t = _load_template(schema_path)
        templates[t.id] = t
    return templates


TEMPLATES: dict[str, FormTemplate] = load_templates()


def template_for_service(service_id: str) -> FormTemplate | None:
    for t in TEMPLATES.values():
        if service_id in t.service_ids:
            return t
    return None


# ----------------------------------------------------------------------------- validation

def _digits_only(value: str) -> str:
    return re.sub(r"\D", "", value)


def _normalise_one(f: FormField, raw: str) -> tuple[str, str | None]:
    """Return (normalised value, problem or None) for a non-empty raw value."""
    value = " ".join(str(raw).split())
    if f.kind == "radio":
        key = value.lower().replace(" ", "_").replace("-", "_")
        if f.options and key in f.options:
            return key, None
        # accept option labels too ("Change of address")
        if f.option_labels:
            for opt, label in f.option_labels.items():
                if label.lower() == value.lower():
                    return opt, None
        choices = ", ".join(f.options or {})
        return value, f"must be one of: {choices}"
    if f.kind == "qid":
        digits = _digits_only(value)
        if value != digits or len(digits) != 11:
            return value, "QID number must be exactly 11 digits"
        return digits, None
    if f.kind == "digits":
        digits = _digits_only(value)
        if not digits or digits != value.replace(" ", ""):
            return value, "must contain digits only"
        if f.maxlen and len(digits) > f.maxlen:
            return value, f"must be at most {f.maxlen} digits"
        return digits, None
    if f.kind == "phone":
        compact = value.replace(" ", "").replace("-", "")
        if f.international:
            digits = _digits_only(compact)
            if not re.fullmatch(r"\+?\d+", compact) or not 6 <= len(digits) <= 15:
                return value, "must be a phone number with country code, e.g. +44 7700 900123"
            return ("+" if compact.startswith("+") else "") + digits, None
        m = re.fullmatch(r"(?:\+?974|00974)?(\d{8})", compact)
        if not m:
            return value, "must be an 8-digit Qatar number (optionally with +974)"
        return m.group(1), None
    if f.kind == "email":
        if not _EMAIL_RE.match(value):
            return value, "must be a valid email address, e.g. name@example.com"
        return value, None
    if f.kind == "date":
        m = _ISO_DATE_RE.match(value)
        if not m:
            return value, "must be a date in the form YYYY-MM-DD"
        try:
            date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return value, "is not a real calendar date"
        return value, None
    # text
    if f.maxlen and len(value) > f.maxlen:
        return value, f"must be at most {f.maxlen} characters"
    return value, None


def apply_defaults(template: FormTemplate, values: dict[str, str]) -> dict[str, str]:
    """Copy of ``values`` with schema defaults filled in (undertaking name, today's date)."""
    out = {k: ("" if v is None else str(v)) for k, v in values.items()}
    for f in template.fields:
        if (out.get(f.id) or "").strip():
            continue
        if f.default_from and (out.get(f.default_from) or "").strip():
            out[f.id] = out[f.default_from]
        elif f.default == "today":
            out[f.id] = date.today().isoformat()
    return out


def normalise(template: FormTemplate, values: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Return (normalised values, problems). Empty values are dropped from the result."""
    values = apply_defaults(template, values)
    out: dict[str, str] = {}
    problems: dict[str, str] = {}
    for f in template.fields:
        raw = values.get(f.id)
        if raw is None or not str(raw).strip():
            if f.is_required(values):
                problems[f.id] = f"{f.label} is required"
            continue
        value, problem = _normalise_one(f, str(raw))
        if problem:
            problems[f.id] = f"{f.label} {problem}"
        else:
            out[f.id] = value
    return out, problems


def validate(template: FormTemplate, values: dict[str, str]) -> dict[str, str]:
    """``{field_id: problem}`` for missing required fields and invalid values; empty when OK."""
    return normalise(template, values)[1]


# ----------------------------------------------------------------------------- filling

def _font_name(widget) -> str:
    name = (widget.text_font or "helv").lower()
    return name if name in _BASE14 else "helv"


def _fit_fontsize(widget, text: str, start: float) -> tuple[float, bool]:
    """Largest size between ``start`` and MIN_FONT_SIZE at which ``text`` fits the widget width."""
    available = widget.rect.width - TEXT_PADDING_PT
    fontname = _font_name(widget)
    size = start
    while size >= MIN_FONT_SIZE:
        try:
            width = pymupdf.get_text_length(text, fontname=fontname, fontsize=size)
        except Exception:
            width = pymupdf.get_text_length(text, fontname="helv", fontsize=size)
        if width <= available:
            return size, True
        size = round(size - 0.5, 1)
    return MIN_FONT_SIZE, False


def _widget_plan(template: FormTemplate, values: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Map widget name -> text value, and radio group name -> chosen on-state."""
    text: dict[str, str] = {}
    radios: dict[str, str] = {}
    for f in template.fields:
        value = values.get(f.id)
        if not value:
            continue
        if f.kind == "radio":
            radios[f.widgets[0]] = (f.options or {})[value]
        elif f.kind == "date":
            y, m, d = value.split("-")
            parts = {"day": d, "month": m, "year": y}
            names = f.date_parts or ["day", "month", "year"]
            for widget_name, part in zip(f.widgets, names):
                text[widget_name] = parts[part]
        elif len(f.widgets) > 1:
            chars = list(value)
            for widget_name, ch in zip(f.widgets, chars):
                text[widget_name] = ch
        else:
            text[f.widgets[0]] = value
    return text, radios


def _output_dir(out_dir: str | Path | None) -> Path:
    if out_dir is None:
        out_dir = Path(tempfile.gettempdir()) / "tayseer_forms" / secrets.token_hex(8)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def fill(template_id: str, values: dict[str, str], out_dir: str | Path | None = None,
         *, flatten: bool = False) -> FilledForm:
    """Fill the official template and return the PDF path, preview PNGs, values used and warnings.

    Raises ``KeyError`` for an unknown template and ``FormValidationError`` when ``validate``
    reports problems.  ``flatten=True`` additionally bakes the widgets into static page content
    (the form is then no longer editable); it is skipped with a warning when the installed
    PyMuPDF has no ``Document.bake``.
    """
    template = TEMPLATES[template_id]
    clean, problems = normalise(template, values)
    if problems:
        raise FormValidationError(problems)

    warnings: list[str] = []
    labels = {f.id: f.label for f in template.fields}
    if template.script == "latin":
        for fid, value in clean.items():
            if _ARABIC_RE.search(value):
                warnings.append(f"{labels[fid]} contains Arabic letters; the MOI form expects Latin script")

    text_plan, radio_plan = _widget_plan(template, clean)
    widget_to_field = {w: f for f in template.fields for w in f.widgets}

    doc = pymupdf.open(template.pdf_path)
    try:
        seen: set[str] = set()
        for page in doc:
            for widget in page.widgets():
                name = widget.field_name
                if widget.field_type == pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON:
                    if name not in radio_plan:
                        continue
                    seen.add(name)
                    if widget.on_state() == radio_plan[name]:
                        widget.field_value = widget.on_state()
                        widget.update()
                    continue
                if name not in text_plan:
                    continue
                seen.add(name)
                value = text_plan[name]
                start = widget.text_fontsize or DEFAULT_FONT_SIZE
                size, fits = _fit_fontsize(widget, value, start)
                widget.text_fontsize = size
                widget.field_value = value
                widget.update()
                if not fits:
                    label = widget_to_field[name].label
                    warnings.append(f"{label} does not fit the box; shorten it")
        for name in set(text_plan) | set(radio_plan):
            if name not in seen:
                warnings.append(f"{labels[widget_to_field[name].id]} could not be written: widget missing in template")

        if flatten:
            if hasattr(doc, "bake"):
                doc.bake(annots=False, widgets=True)
            else:
                warnings.append("flatten skipped: this PyMuPDF has no Document.bake")

        target = _output_dir(out_dir)
        pdf_path = target / f"{template.output_basename}_{date.today().strftime('%Y%m%d')}.pdf"
        doc.save(str(pdf_path), garbage=3, deflate=True)
    finally:
        doc.close()

    preview_paths = render_previews(pdf_path)
    return FilledForm(pdf_path=str(pdf_path), preview_paths=preview_paths,
                      values_used=clean, warnings=warnings)


def render_previews(pdf_path: str | Path, dpi: int = PREVIEW_DPI) -> list[str]:
    pdf_path = Path(pdf_path)
    paths: list[str] = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            png = pdf_path.with_name(f"{pdf_path.stem}_p{i}.png")
            page.get_pixmap(dpi=dpi).save(str(png))
            paths.append(str(png))
    return paths


# ----------------------------------------------------------------------------- reading back

def read_back(pdf_path: str | Path) -> dict[str, str]:
    """Widget values keyed by widget name. Radio groups map to the selected on-state (or "Off");
    each button is also listed as ``"<group>#<on_state>"``."""
    out: dict[str, str] = {}
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            for w in page.widgets():
                if w.field_type == pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON:
                    state = w.on_state()
                    selected = w.field_value not in (None, "", "Off", False)
                    out[f"{w.field_name}#{state}"] = state if selected else "Off"
                    if selected:
                        out[w.field_name] = state
                    else:
                        out.setdefault(w.field_name, "Off")
                else:
                    out[w.field_name] = "" if w.field_value is None else str(w.field_value)
    return out


def values_from_pdf(template: FormTemplate, pdf_path: str | Path) -> dict[str, str]:
    """Reassemble field values (per-character boxes joined, dates back to ISO) from a filled PDF."""
    widgets = read_back(pdf_path)
    values: dict[str, str] = {}
    for f in template.fields:
        if f.kind == "radio":
            state = widgets.get(f.widgets[0], "Off")
            for opt, on_state in (f.options or {}).items():
                if on_state == state:
                    values[f.id] = opt
        elif f.kind == "date":
            names = f.date_parts or ["day", "month", "year"]
            parts = {part: widgets.get(name, "") for name, part in zip(f.widgets, names)}
            if all(parts.get(p) for p in ("day", "month", "year")):
                values[f.id] = f"{parts['year']}-{parts['month'].zfill(2)}-{parts['day'].zfill(2)}"
        else:
            joined = "".join(widgets.get(name, "") for name in f.widgets)
            if joined:
                values[f.id] = joined
    return values
