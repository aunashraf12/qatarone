"""Practice-form prefilling and export.

Schemas live in ``data/forms/practice_forms.json`` (documented there). A practice form is QatarOne's own
checklist-style form, clearly labelled as NOT an official form: no verified official template exists in the
knowledge base, so none is imitated.

Values come only from the session profile, i.e. fields the user confirmed from an uploaded document, or
values the user types into the form. A field with no source stays empty and is listed as missing.
"""
from __future__ import annotations

import json
import re
import tempfile
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Any, Optional

from documents import parse_date

FORMS_FILE = Path(__file__).parent / "data" / "forms" / "practice_forms.json"


@lru_cache(maxsize=1)
def _spec() -> dict:
    return json.loads(FORMS_FILE.read_text(encoding="utf-8"))


def disclaimer() -> str:
    return _spec()["disclaimer"]


def form_for(service_id: str) -> Optional[dict]:
    return next((f for f in _spec()["forms"] if service_id in f["service_ids"]), None)


def prefill(state: dict, service_id: str) -> Optional[dict]:
    """Create or refresh the practice form for a task from confirmed profile data.

    Values the user typed are kept. Returns the form instance, or None when no practice form exists.
    """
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


def problems(instance: dict) -> list[str]:
    """Why the form cannot be approved yet (empty list = complete)."""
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
    return (sum(1 for v in values if v.get("value") and v.get("source") not in ("", "typed by you")),
            sum(1 for v in values if v.get("value")), len(instance["values"]))


def rows(instance: dict) -> list[list[str]]:
    schema = form_for(instance["service_id"])
    out = []
    for field in schema["fields"]:
        entry = instance["values"].get(field["id"]) or {}
        hint = ("Choose: " + " / ".join(field["options"])) if field["kind"] == "choice" else ""
        label = field["label"] + (" *" if field["required"] else "")
        out.append([label, entry.get("value", ""), entry.get("source") or hint or ("Type this in" if not entry.get("value") else "")])
    return out


def apply_edits(instance: dict, table: list[list[Any]]) -> None:
    schema = form_for(instance["service_id"])
    by_label = {str(r[0]).replace(" *", "").strip(): ("" if r[1] is None else str(r[1]).strip()) for r in table or [] if r and len(r) >= 2}
    changed = False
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


def render_html(instance: dict) -> str:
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
    json_path.write_text(json.dumps({"form_id": instance["form_id"], "title": instance["title"], "official": False,
                                     "disclaimer": disclaimer(), "status": instance["status"], "practice_reference": instance.get("reference"),
                                     "fields": {k: v for k, v in instance["values"].items()}}, ensure_ascii=False, indent=2), encoding="utf-8")
    return [str(html_path), str(json_path)]
