"""Form prefilling: official PDF templates (``pdf_forms``) and Tayseer's practice forms, behind one API.

A service with an official template (``pdf_forms.template_for_service``) gets an *official* form instance:
``state["forms"][service_id] = {"template_id", "values": {field_id: {"value", "source", "status"}}, "generated", ...}``
where ``status`` is one of ``confirmed`` (from a confirmed document or the user's own words), ``extracted``
(from a document but flagged by the reader, needs a look), ``missing`` or ``conflicting`` (the user said one
thing, a confirmed document says another). Any other service with a schema in ``data/forms/practice_forms.json``
keeps the practice form: Tayseer's own checklist-style form, clearly labelled as NOT an official form.

Values come only from the session profile (fields the user confirmed from an uploaded document), from answers
the user gives in the chat, or from edits on the Form tab. A field with no source stays empty and is listed as
missing. Generating the official PDF fills the template locally; nothing is submitted anywhere.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Any, Optional

from datetime import datetime

from documents import parse_date

FORMS_FILE = Path(__file__).parent / "data" / "forms" / "practice_forms.json"
STATUSES = ("confirmed", "extracted", "missing", "conflicting")
STATUS_LABEL = {"confirmed": "Confirmed", "extracted": "Needs review", "missing": "Missing", "conflicting": "Conflicting"}
USER_SOURCES = ("typed by you", "you said")


@lru_cache(maxsize=1)
def _spec() -> dict:
    return json.loads(FORMS_FILE.read_text(encoding="utf-8"))


def disclaimer() -> str:
    return _spec()["disclaimer"]


def form_for(service_id: str) -> Optional[dict]:
    """The practice-form schema for a service (None when it has none or has an official template instead)."""
    if template_for(service_id) is not None:
        return None
    return next((f for f in _spec()["forms"] if service_id in f["service_ids"]), None)


def template_for(service_id: str):
    """The official PDF template for a service, or None."""
    try:
        import pdf_forms
    except Exception:                                 # optional dependency missing: practice forms still work
        return None
    return pdf_forms.template_for_service(service_id)


def has_form(service_id: str) -> bool:
    return template_for(service_id) is not None or form_for(service_id) is not None


def is_official(instance: Optional[dict]) -> bool:
    return bool(instance and instance.get("template_id"))


def _shown(kind: str, value: Any) -> str:
    """A value as it may appear in chat text: identifiers (QID, phone) keep their last four digits only."""
    value = "" if value is None else str(value)
    if kind in ("qid", "phone") and len(value) > 4:
        return "•" * (len(value) - 4) + value[-4:]
    return value


def _template_of(instance: dict):
    import pdf_forms
    return pdf_forms.TEMPLATES[instance["template_id"]]


def field_specs(service_id: str) -> list[dict]:
    """One vocabulary for both kinds: ``{id, label, kind, required, options, profile, question}``."""
    template = template_for(service_id)
    if template is not None:
        return [{"id": f.id, "label": f.label, "kind": f.kind, "required": f.required or bool(f.required_if),
                 "options": [(k, (f.option_labels or {}).get(k, k.replace("_", " ").capitalize())) for k in (f.options or {})],
                 "profile": f.profile_key, "question": f.question, "note": f.note} for f in template.fields]
    schema = form_for(service_id)
    if schema is None:
        return []
    return [{"id": f["id"], "label": f["label"], "kind": f["kind"], "required": f["required"],
             "options": [(o, o) for o in f.get("options", [])], "profile": f.get("profile"),
             "question": f"What should I put for “{f['label']}”?"} for f in schema["fields"]]


# --------------------------------------------------------------------------- prefill
def prefill(state: dict, service_id: str) -> Optional[dict]:
    """Create or refresh the form for a task from confirmed profile data. Values the user gave are kept.

    Returns the form instance, or None when the service has neither an official template nor a practice form.
    """
    template = template_for(service_id)
    if template is not None:
        return _prefill_official(state, template, service_id)
    schema = form_for(service_id)
    if schema is None:
        return None
    profile = state.get("profile", {})
    forms = state.setdefault("forms", {})
    instance = forms.get(service_id) or {"form_id": schema["form_id"], "title": schema["title"], "service_id": service_id,
                                         "status": "draft", "reference": None, "values": {}}
    for field in schema["fields"]:
        current = instance["values"].get(field["id"]) or {}
        if current.get("source") == "typed by you" and current.get("value"):
            continue
        entry = profile.get(field["profile"]) if field.get("profile") else None
        if entry and entry.get("confirmed") and entry.get("value"):
            instance["values"][field["id"]] = {"value": entry["value"], "source": entry["source"]}
        elif not current.get("value"):
            instance["values"][field["id"]] = {"value": "", "source": ""}
    forms[service_id] = instance
    return instance


def _clean_official(template, field_id: str, raw: str) -> str:
    import pdf_forms
    clean, _ = pdf_forms.normalise(template, {field_id: raw})
    return clean.get(field_id, raw)


def _seen_ok(current: dict, doc_value: str) -> bool:
    """Has the user already seen (and decided over) this document value? ``seen`` is True after a Form-tab edit,
    or the value(s) shown in the conflict question the user answered."""
    seen = current.get("seen")
    if seen is True:
        return True
    return doc_value in (seen if isinstance(seen, list) else [seen])


def _prefill_official(state: dict, template, service_id: str) -> dict:
    profile = state.get("profile", {})
    forms = state.setdefault("forms", {})
    instance = forms.get(service_id) or {"form_id": template.id, "template_id": template.id, "title": f"Official form: {template.title}",
                                         "service_id": service_id, "status": "draft", "reference": None, "values": {},
                                         "generated": None, "source_url": template.source_url}
    for f in template.fields:
        current = instance["values"].get(f.id) or {}
        entry = profile.get(f.profile_key) if f.profile_key else None
        doc_value = _clean_official(template, f.id, entry["value"]) if entry and entry.get("confirmed") and entry.get("value") else ""
        if current.get("source") in USER_SOURCES and current.get("value"):
            if doc_value and doc_value != current["value"] and not _seen_ok(current, doc_value):
                current.update(status="conflicting", alt={"value": doc_value, "source": entry["source"]})
            elif current.get("status") == "conflicting" and (not doc_value or doc_value == current["value"]):
                current.update(status="confirmed")
                current.pop("alt", None)
            continue
        if doc_value:
            status = "extracted" if entry.get("flag") else "confirmed"
            record = {"value": doc_value, "source": entry["source"], "status": status}
            other = entry.get("alt")                  # another confirmed document says something else (documents.confirm)
            if other and other.get("value") and other["value"] != doc_value:
                if current.get("status") == "confirmed" and current.get("value") == doc_value and current.get("seen"):
                    record["seen"] = current["seen"]  # the user already settled it on the Form tab
                else:
                    record.update(status="conflicting", alt={"value": other["value"], "source": other["source"]})
            elif current.get("status") == "confirmed" and current.get("value") == doc_value:
                record["status"] = "confirmed"        # approved on the Form tab: a flag on the document no longer matters
            instance["values"][f.id] = record
        elif not current.get("value"):
            record = {"value": "", "source": "", "status": "missing"}
            for keep in ("skipped", "attempts"):
                if current.get(keep):
                    record[keep] = current[keep]
            instance["values"][f.id] = record
    forms[service_id] = instance
    return instance


# --------------------------------------------------------------------------- validation
def _check(field: dict, value: str) -> Optional[str]:
    if not value:
        return "Required" if field["required"] else None
    if field["kind"] == "qid" and not re.fullmatch(r"\d{11}", value):
        return "A QID number has 11 digits"
    if field["kind"] == "date" and not parse_date(value):
        return "Use a date like 2027-03-31"
    if field["kind"] == "choice" and value not in field.get("options", []):
        return "Choose one of: " + ", ".join(field["options"])
    return None


def _official_values(instance: dict, statuses: tuple[str, ...] = ("confirmed", "extracted", "conflicting")) -> dict[str, str]:
    return {k: v["value"] for k, v in instance["values"].items() if v.get("value") and v.get("status", "confirmed") in statuses}


def problems(instance: dict) -> list[str]:
    """Why the form cannot be approved yet (empty list = complete)."""
    if is_official(instance):
        import pdf_forms
        template = _template_of(instance)
        issues = pdf_forms.validate(template, _official_values(instance))
        out = [issues[f.id] for f in template.fields if f.id in issues]
        for f in template.fields:
            entry = instance["values"].get(f.id) or {}
            if entry.get("status") == "conflicting" and f.id not in issues:
                out.append(f"{f.label}: you said {_shown(f.kind, entry['value'])} but your document says "
                           f"{_shown(f.kind, entry.get('alt', {}).get('value', '?'))}")
        return out
    schema = form_for(instance["service_id"])
    out = []
    for field in schema["fields"]:
        issue = _check(field, (instance["values"].get(field["id"]) or {}).get("value", ""))
        if issue and (field["required"] or issue != "Required"):
            out.append(f"{field['label']}: {issue}")
    return out


def filled_counts(instance: dict) -> tuple[int, int, int]:
    """(filled from documents, filled in total, total fields)."""
    values = instance["values"].values()
    return (sum(1 for v in values if v.get("value") and v.get("source") not in ("", *USER_SOURCES)),
            sum(1 for v in values if v.get("value")), len(instance["values"]))


def missing_required(instance: dict) -> list[str]:
    """Official forms: required field ids still to ask for, in form order (conflicts count as unresolved)."""
    if not is_official(instance):
        return []
    template = _template_of(instance)
    values = _official_values(instance)
    out = []
    for f in template.required_fields(values):
        entry = instance["values"].get(f.id) or {}
        if entry.get("skipped"):
            continue
        if not entry.get("value") or entry.get("status") == "conflicting":
            out.append(f.id)
    return out


def next_question(instance: dict) -> Optional[str]:
    missing = missing_required(instance)
    return missing[0] if missing else None


def options_for(instance: dict, field_id: str) -> list[tuple[str, str]]:
    spec = next((s for s in field_specs(instance["service_id"]) if s["id"] == field_id), None)
    return spec["options"] if spec else []


def question_for(instance: dict, field_id: str) -> str:
    spec = next((s for s in field_specs(instance["service_id"]) if s["id"] == field_id), None)
    if spec is None:
        return ""
    entry = instance["values"].get(field_id) or {}
    if entry.get("status") == "conflicting" and entry.get("alt"):
        mine = (f"you said {_shown(spec['kind'], entry['value'])}" if entry.get("source") in USER_SOURCES
                else f"your {entry.get('source') or 'document'} shows {_shown(spec['kind'], entry['value'])}")
        return (f"One thing to settle for the {spec['label'].lower()}: {mine}, but your {entry['alt']['source']} shows "
                f"{_shown(spec['kind'], entry['alt']['value'])}. Which one is right?")
    question = spec["question"]
    if spec["options"]:
        question += " " + " / ".join(label for _, label in spec["options"])
    return f"For the official form I still need one detail. {question}"


def _normalise_answer(spec: dict, text: str) -> str:
    text = " ".join(text.strip().split())
    if spec["kind"] == "radio" and spec["options"]:
        low = text.lower().strip(".!")
        for value, label in spec["options"]:
            if low in (value.lower(), label.lower()) or low.startswith(label.lower()) or label.lower().startswith(low):
                return value
        for value, label in spec["options"]:
            if re.search(rf"\b{re.escape(label.lower())}\b", low) or re.search(rf"\b{re.escape(value.lower().replace('_', ' '))}\b", low):
                return value
        return text
    if spec["kind"] == "date" and parse_date(text):
        return parse_date(text)
    if spec["kind"] in ("digits", "qid"):
        m = re.search(r"\d[\d\s-]*", text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")))
        if m and re.sub(r"\D", "", text) == re.sub(r"\D", "", m[0]):
            return re.sub(r"\D", "", m[0])
    if spec["kind"] == "phone":
        return re.sub(r"[^\d+]", "", text) if re.fullmatch(r"[\d\s+()-]+", text) else text
    if spec["kind"] == "email":
        m = re.search(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", text)
        return m[0] if m else text
    return re.sub(r"^(it'?s|it is|my \w+ is|the \w+ is)\s+", "", text, flags=re.I)


def answer_field(instance: dict, field_id: str, text: str) -> Optional[str]:
    """Store what the user said for one field. Returns a problem to read back, or None when accepted."""
    spec = next((s for s in field_specs(instance["service_id"]) if s["id"] == field_id), None)
    if spec is None:
        return "I don't have a field by that name."
    value = _normalise_answer(spec, text)
    if not value:
        return f"{spec['label']} cannot be empty"
    if is_official(instance):
        import pdf_forms
        template = _template_of(instance)
        issues = pdf_forms.validate(template, {field_id: value})
        if field_id in issues:
            return issues[field_id]
        clean, _ = pdf_forms.normalise(template, {field_id: value})
        value = clean.get(field_id, value)
    else:
        issue = _check(spec, value)
        if issue:
            return f"{spec['label']}: {issue}"
    current = instance["values"].get(field_id) or {}
    record = {"value": value, "source": "you said", "status": "confirmed"}
    if current.get("alt"):                            # both sides of the conflict were shown: neither may re-raise it
        record["seen"] = [current["alt"]["value"]] + ([current["value"]] if current.get("value") else [])
        if len(record["seen"]) == 1:
            record["seen"] = record["seen"][0]
    instance["values"][field_id] = record
    _forget_generated(instance)
    return None


def skip_field(instance: dict, field_id: str) -> None:
    entry = instance["values"].setdefault(field_id, {"value": "", "source": "", "status": "missing"})
    entry["skipped"] = True


# --------------------------------------------------------------------------- editing on the Form tab
def rows(instance: dict) -> list[list[str]]:
    if is_official(instance):
        template = _template_of(instance)
        out = []
        for f in template.fields:
            entry = instance["values"].get(f.id) or {}
            label = f.label + (" *" if f.required else "")
            out.append([label, entry.get("value", ""), status_text(entry, f.kind, options_for(instance, f.id), required=f.required, note=f.note)])
        return out
    schema = form_for(instance["service_id"])
    out = []
    for field in schema["fields"]:
        entry = instance["values"].get(field["id"]) or {}
        hint = ("Choose: " + " / ".join(field["options"])) if field["kind"] == "choice" else ""
        label = field["label"] + (" *" if field["required"] else "")
        out.append([label, entry.get("value", ""), entry.get("source") or hint or ("Type this in" if not entry.get("value") else "")])
    return out


def status_text(entry: dict, kind: str = "text", options: Optional[list[tuple[str, str]]] = None, *,
                required: bool = True, note: Optional[str] = None) -> str:
    status = entry.get("status") or ("confirmed" if entry.get("value") else "missing")
    if status == "conflicting" and entry.get("alt"):
        return f"Conflicting · you said {entry['value']}, {entry['alt']['source']} says {entry['alt']['value']}"
    if status == "missing" and not required:
        return "Optional · " + (note or "leave blank if it doesn't apply")
    if status == "missing":
        return "Missing · choose: " + " / ".join(l for _, l in options) if options else "Missing · type it in"
    return f"{STATUS_LABEL[status]} · {entry.get('source', '')}".rstrip(" ·")


def apply_edits(instance: dict, table: list[list[Any]]) -> None:
    by_label = {str(r[0]).replace(" *", "").strip(): ("" if r[1] is None else str(r[1]).strip()) for r in table or [] if r and len(r) >= 2}
    changed = False
    if is_official(instance):
        template = _template_of(instance)
        for f in template.fields:
            new = by_label.get(f.label)
            current = instance["values"].get(f.id) or {"value": "", "source": "", "status": "missing"}
            if new is None:
                continue
            if new != str(current.get("value", "")):
                spec = next(s for s in field_specs(instance["service_id"]) if s["id"] == f.id)
                value = _normalise_answer(spec, new) if new else ""
                # an edit on the Form tab is the user's explicit decision over whatever the documents say
                record = {"value": value, "source": "typed by you" if value else "", "status": "confirmed" if value else "missing"}
                if value:
                    record["seen"] = True
                instance["values"][f.id] = record
                changed = True
            elif new and current.get("status") in ("extracted", "conflicting"):
                current["status"] = "confirmed"       # the user looked at the table and kept it
                current["seen"] = True
                current.pop("alt", None)
                changed = True
        if changed:
            _forget_generated(instance)
            if instance["status"] != "draft":
                instance["status"] = "draft"
        return
    schema = form_for(instance["service_id"])
    for field in schema["fields"]:
        new = by_label.get(field["label"])
        current = instance["values"].get(field["id"]) or {"value": "", "source": ""}
        if new is None or new == str(current.get("value", "")):
            continue
        if field["kind"] == "date" and parse_date(new):
            new = parse_date(new)
        if field["kind"] == "choice":
            new = next((o for o in field["options"] if o.lower().startswith(new.lower())), new)
        instance["values"][field["id"]] = {"value": new, "source": "typed by you" if new else ""}
        changed = True
    if changed and instance["status"] != "draft":
        instance["status"] = "draft"          # an edited form must be approved again
        instance["reference"] = None


# --------------------------------------------------------------------------- official PDF
def _forget_generated(instance: dict) -> None:
    generated = instance.get("generated")
    if not generated:
        return
    for path in [generated.get("pdf"), *(generated.get("previews") or [])]:
        try:
            if path:
                Path(path).unlink(missing_ok=True)
        except OSError:
            pass
    instance["generated"] = None


def generate(instance: dict, out_dir: Optional[str] = None) -> tuple[Optional[dict], list[str]]:
    """Fill the official template with confirmed values only. Returns ``(generated, problems)``.

    ``generated`` is ``{"pdf", "previews", "at", "warnings", "fields"}`` and is also stored on the instance.
    Nothing is submitted: the PDF is prepared for the user to download, sign and file themselves.
    """
    if not is_official(instance):
        return None, ["This service has a practice form only; use Export."]
    import pdf_forms
    template = _template_of(instance)
    values = _official_values(instance, ("confirmed",))
    issues = pdf_forms.validate(template, values)
    out = []
    for f in template.fields:
        entry = instance["values"].get(f.id) or {}
        if f.id in issues and entry.get("value") and entry.get("status") == "extracted":
            out.append(f"{f.label}: read from your {entry.get('source', 'document')} but not approved yet. Save the Form tab to approve it.")
        elif f.id in issues and entry.get("status") == "conflicting":
            out.append(f"{f.label}: you said {_shown(f.kind, entry['value'])} but your document says "
                       f"{_shown(f.kind, entry.get('alt', {}).get('value', '?'))}. Settle it first.")
        elif f.id in issues:
            out.append(issues[f.id])
    if out:
        return None, out
    _forget_generated(instance)
    filled = pdf_forms.fill(template.id, values, out_dir)
    instance["generated"] = {"pdf": filled.pdf_path, "previews": list(filled.preview_paths), "at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "warnings": list(filled.warnings), "fields": len(filled.values_used)}
    return instance["generated"], []


def generated_ready(instance: Optional[dict]) -> bool:
    generated = (instance or {}).get("generated") or {}
    return bool(generated.get("pdf")) and os.path.exists(generated["pdf"])


# --------------------------------------------------------------------------- rendering and export
def render_html(instance: dict) -> str:
    if is_official(instance):
        template = _template_of(instance)
        status = {"draft": "Draft", "approved": "Checked by you", "simulated": "Checked by you"}.get(instance["status"], instance["status"])
        generated = instance.get("generated") or {}
        link = (f' · <a href="{escape(template.source_url, quote=True)}" target="_blank" rel="noopener noreferrer">official template ↗</a>'
                if template.source_url.startswith("https://") else "")
        out = [f'<div class="practice-form official-form"><div class="form-banner official">OFFICIAL {escape(template.title.upper())} TEMPLATE · FILLED ON THIS SERVER · NOT SUBMITTED</div>'
               f'<h3>{escape(template.title)}</h3><p class="form-status">Status: <b>{status}</b>'
               + (f' · PDF generated {escape(generated["at"][11:16])} UTC' if generated_ready(instance) else "") + f"{link}</p><table>"]
        for f in template.fields:
            entry = instance["values"].get(f.id) or {}
            value = entry.get("value", "")
            st = entry.get("status") or ("confirmed" if value else "missing")
            label = next((l for v, l in options_for(instance, f.id) if v == value), value) if f.kind == "radio" else value
            cell = escape(label) if value else '<span class="missing">needs your input</span>' if f.required else '<span class="optional">optional</span>'
            out.append(f'<tr><th>{escape(f.label)}{" *" if f.required else ""}</th><td>{cell}</td>'
                       f'<td class="src"><span class="field-status {st}">'
                       f'{escape(status_text(entry, f.kind, options_for(instance, f.id), required=f.required, note=f.note))}</span></td></tr>')
        out.append('</table><p class="form-note">Fill-in only: Tayseer prepares the official PDF for you to check, sign and submit yourself. '
                   'Signature and date are left for you. Nothing is sent to the Ministry.</p></div>')
        return "".join(out)
    schema = form_for(instance["service_id"])
    status = {"draft": "Draft", "approved": "Approved by you", "simulated": "Practice submission done"}[instance["status"]]
    out = [f'<div class="practice-form"><div class="form-banner">PRACTICE FORM · NOT AN OFFICIAL DOCUMENT</div>'
           f'<h3>{escape(schema["title"])}</h3><p class="form-status">Status: <b>{status}</b>'
           + (f' · Practice reference <code>{escape(instance["reference"])}</code>' if instance.get("reference") else "") + "</p><table>"]
    for field in schema["fields"]:
        entry = instance["values"].get(field["id"]) or {}
        value = entry.get("value", "")
        issue = _check(field, value)
        cell = escape(value) if value else '<span class="missing">needs your input</span>'
        note = escape(entry.get("source") or "")
        if issue and value:
            note = f'<span class="missing">{escape(issue)}</span>'
        out.append(f'<tr><th>{escape(field["label"])}{" *" if field["required"] else ""}</th><td>{cell}</td><td class="src">{note}</td></tr>')
    out.append(f'</table><p class="form-note">{escape(disclaimer())}</p></div>')
    return "".join(out)


def export(instance: dict, directory: Optional[str] = None) -> list[str]:
    """Write a printable HTML file and a JSON file; returns their paths."""
    directory = Path(directory or tempfile.mkdtemp(prefix="qatarone_form_"))
    directory.mkdir(parents=True, exist_ok=True)
    stem = instance["form_id"].replace(".", "_")
    style = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:720px;margin:32px auto;color:#30282b}"
             ".form-banner{background:#861b3e;color:#fff;padding:8px 12px;font-size:12px;letter-spacing:1px}"
             "table{border-collapse:collapse;width:100%}th,td{border:1px solid #e1d5ce;padding:8px;text-align:left;font-size:14px}"
             "th{width:38%;background:#faf6f2}.src{color:#8a7a7c;font-size:12px}.missing{color:#a3382f}.form-note{font-size:12px;color:#766b6a}")
    html_path = directory / f"{stem}.html"
    html_path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{escape(instance['title'])}</title>"
                         f"<style>{style}</style></head><body>{render_html(instance)}</body></html>", encoding="utf-8")
    json_path = directory / f"{stem}.json"
    json_path.write_text(json.dumps({"form_id": instance["form_id"], "title": instance["title"], "official": is_official(instance),
                                     "disclaimer": disclaimer(), "status": instance["status"], "practice_reference": instance.get("reference"),
                                     "fields": {k: v for k, v in instance["values"].items()}}, ensure_ascii=False, indent=2), encoding="utf-8")
    return [str(html_path), str(json_path)]
