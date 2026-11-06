"""Journey summaries as CSV and PDF (no third-party libraries).

Each row states the planning status, the execution state and — separately — how a
completion is evidenced: simulated, self-reported or agency-verified. Document
contents, names and ID numbers are never included.
"""
from __future__ import annotations

import csv
import io
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from .models import EVIDENCE_LABELS, STATE_LABELS, Evidence, ExecState

DISCLAIMER = ("QatarOne is an independent prototype, not a government system. Simulated steps submitted nothing. "
              "Self-reported steps are your own confirmation and were not verified by any agency.")


@dataclass
class SummaryRow:
    service: str
    agency: str
    plan_status: str
    execution: str
    completion: str
    completed_at: str
    pending: str
    official_link: str
    sources: str


def build_summary(graph, steps: list[dict], events: list[dict], provider_label: str, missing_by_task: dict[str, list[str]]) -> list[SummaryRow]:
    by_task = {s["task_id"]: s for s in steps}
    finished = {e["step_id"]: e["ts"] for e in events if e["to_state"] == ExecState.SUCCEEDED.value}
    rows = []
    for node in graph.nodes if graph else []:
        if not node.task:
            continue
        step = by_task.get(node.id)
        evidence = Evidence(step["evidence"]) if step else Evidence.NONE
        if node.status.value == "completed" and evidence == Evidence.NONE:
            evidence = Evidence.USER_REPORTED          # ticked in the checklist by the user
        sources = sorted({s.url for s in graph.sources if s.id in node.task.source_ids and s.url})
        rows.append(SummaryRow(
            service=node.task.title,
            agency=node.service.provider if node.service else "",
            plan_status=node.status.value.replace("_", " "),
            execution=STATE_LABELS[ExecState(step["state"])] if step else "Not started",
            completion=EVIDENCE_LABELS[evidence],
            completed_at=finished.get(node.id, ""),
            pending="; ".join(missing_by_task.get(node.id, [])),
            official_link=(node.service.service_url or "") if node.service else "",
            sources=" ".join(sources),
        ))
    return rows


def to_csv(rows: list[SummaryRow]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Service", "Agency", "Plan status", "Execution", "Completion evidence", "Completed at (UTC)",
                     "Pending requirements", "Official link", "Sources"])
    for r in rows:
        writer.writerow([r.service, r.agency, r.plan_status, r.execution, r.completion, r.completed_at, r.pending,
                         r.official_link, r.sources])
    writer.writerow([])
    writer.writerow([DISCLAIMER])
    return buffer.getvalue()


# ---------------------------------------------------------------------- minimal PDF
def _pdf_text(value: str) -> str:
    value = value.encode("latin-1", "replace").decode("latin-1")   # base-14 fonts: Latin-1 only
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf(lines: list[tuple[str, int, bool]]) -> bytes:
    """Lay out (text, size, bold) lines on A4 pages with simple wrapping."""
    pages, current, y = [], [], 800
    for text, size, bold in lines:
        width = int(95 * 10 / size)
        for chunk in textwrap.wrap(text, width) or [""]:
            if y < 50:
                pages.append(current)
                current, y = [], 800
            current.append((chunk, size, bold, y))
            y -= size + 5
    pages.append(current)
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None,
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"]
    kids = []
    for page in pages:
        stream = "".join(f"BT /{'F2' if bold else 'F1'} {size} Tf 50 {yy} Td ({_pdf_text(t)}) Tj ET\n"
                         for t, size, bold, yy in page).encode("latin-1")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"endstream")
        content_ref = len(objects)
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {content_ref} 0 R "
                       "/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(out))
        body = obj if isinstance(obj, bytes) else obj.encode("latin-1")
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def to_pdf(rows: list[SummaryRow], events: list[dict], provider_label: str, generated: Optional[datetime] = None) -> bytes:
    generated = generated or datetime.now(timezone.utc)
    lines: list[tuple[str, int, bool]] = [
        ("QatarOne journey summary", 16, True),
        (f"Generated {generated.strftime('%Y-%m-%d %H:%M UTC')} - Execution mode: {provider_label}", 9, False),
        (DISCLAIMER, 9, False), ("", 9, False)]
    for r in rows:
        lines += [(r.service, 12, True), (f"Agency: {r.agency or 'not stated'}", 9, False),
                  (f"Plan status: {r.plan_status}   Execution: {r.execution}", 9, False),
                  (f"Completion: {r.completion}" + (f" at {r.completed_at}" if r.completed_at else ""), 9, False)]
        if r.pending:
            lines.append((f"Pending: {r.pending}", 9, False))
        if r.official_link:
            lines.append((f"Official service: {r.official_link}", 9, False))
        if r.sources:
            lines.append((f"Sources: {r.sources}", 8, False))
        lines.append(("", 9, False))
    lines.append(("Activity history", 12, True))
    for e in events[-40:]:
        transition = f"{e['from_state'] or ''} -> {e['to_state']}" if e["to_state"] else ""
        lines.append((f"{e['ts']}  {e['actor']}  {e['action']}  {transition}  {e['result']}", 8, False))
    lines.append(("Non-Latin text (for example Arabic) may appear as '?' in this PDF; the CSV keeps it.", 8, False))
    return _pdf(lines)


def snapshot_rows_dict(rows: list[SummaryRow]) -> list[dict[str, Any]]:
    return [r.__dict__ for r in rows]
