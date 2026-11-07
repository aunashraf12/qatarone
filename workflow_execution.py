"""Execution engine: moves each ready task through its internal steps and stops where a person is needed.

What it does on its own (safe, internal, reversible):
  * checks the journey engine's prerequisites for the task,
  * matches the published document list against the user's confirmed uploads,
  * prefills the form (the official PDF template when one exists, otherwise the practice form) from confirmed data.

Where it always stops and waits for the user (human checkpoints):
  * approving the prepared form,
  * running a *practice* submission (explicit approval; handled by ``MockPortalProvider``),
  * paying (Tayseer never takes or initiates a payment),
  * submitting on the official channel (Metrash / agency portal) and reporting back.

There is no authorised government API, so nothing here contacts an agency. A task is only ever marked
``user_reported`` (the user says they did it) or ``simulated`` (practice run). ``externally_verified`` exists
in the vocabulary for a future integration and is never set by this code.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable, Optional

import documents
import forms
import journey
from facts import DOC_TYPES, doc_types_in

STEP_LABELS = {
    "prerequisites": "Check prerequisites",
    "documents": "Gather the listed documents",
    "prefill": "Prefill the practice form",
    "review": "You review and approve the form",
    "prefill_official": "Prefill the official form",
    "review_official": "Official form: check and download",
    "practice_submit": "Practice submission (simulated)",
    "payment": "Payment checkpoint",
    "official": "Submit on the official channel",
}
MAX_AUTO_STEPS = 60


class ProviderError(RuntimeError):
    """An action provider failed; the step is marked failed and can be retried."""


class MockPortalProvider:
    """Stand-in for a government portal. It accepts a practice form and returns a clearly fake reference.

    It performs no network call and submits nothing to any agency.
    """

    name = "mock_portal"

    def submit(self, instance: dict) -> dict:
        digest = hashlib.sha256((instance["form_id"] + repr(sorted(instance["values"].items()))).encode("utf-8")).hexdigest()
        return {"reference": "PRACTICE-" + digest[:8].upper(), "simulated": True}


PROVIDERS: dict[str, Any] = {"mock_portal": MockPortalProvider()}


def _log(state: dict, task_id: str, step: str, kind: str, text: str) -> None:
    events = state.setdefault("events", [])
    events.append({"at": journey.now(), "task": task_id, "step": step, "kind": kind, "text": text})
    del events[:-200]


def _plan_steps(view: dict) -> list[dict]:
    detail = view["detail"]
    ids = ["prerequisites"]
    if detail["documents"]:
        ids.append("documents")
    official = forms.template_for(view["id"]) is not None
    if official:
        ids += ["prefill", "review"]    # the official PDF is prepared locally; there is no practice portal for it
    elif forms.form_for(view["id"]):
        ids += ["prefill", "review", "practice_submit"]
    if (official or forms.form_for(view["id"])) and detail["fee_is_paid"]:
        ids.append("payment")           # an explicit "I will pay this myself" gate; never an actual payment
    ids.append("official")
    return [{"id": i, "label": STEP_LABELS[i + "_official"] if official and i in ("prefill", "review") else STEP_LABELS[i],
             "status": "pending", "evidence": "", "mode": None, "at": None} for i in ids]


FORM_READY = "Official form ready — download on the Form tab."


def _record(state: dict, view: dict) -> dict:
    record = state.setdefault("execution", {}).get(view["id"])
    if record is None:
        record = {"task_id": view["id"], "status": "in_progress", "steps": _plan_steps(view)}
        state["execution"][view["id"]] = record
    return record


def _finish(step: dict, mode: str, evidence: str) -> None:
    step.update(status="done", mode=mode, evidence=evidence, at=journey.now())


def document_readiness(state: dict, view: dict) -> dict:
    """Compare the published document list with confirmed uploads."""
    have = documents.confirmed_types(state)
    needed = view["detail"]["doc_types"]
    return {"needed": needed, "ready": [t for t in needed if t in have], "missing": [t for t in needed if t not in have],
            "other": [d for d in view["detail"]["documents"] if not doc_types_in(d)]}


def _run_auto(state: dict, view: dict, step: dict) -> bool:
    """Run one automatic step. Returns True when the step finished and the next one may run."""
    task_id = view["id"]
    if step["id"] == "prerequisites":
        checked = [e for e in [*view["blockers"], *view["needs"]]]
        evidence = "No unmet official prerequisite on record for this service." if not checked else "Prerequisites still open."
        _finish(step, "auto", evidence)
        _log(state, task_id, step["id"], "auto", f"Checked prerequisites for “{view['title']}”: clear to start.")
        return True
    if step["id"] == "documents":
        ready = document_readiness(state, view)
        if ready["missing"]:
            names = ", ".join(DOC_TYPES[t]["label"] for t in ready["missing"])
            step.update(status="waiting", evidence=f"Not on file yet: {names}.")
            return False
        if ready["needed"]:
            names = ", ".join(DOC_TYPES[t]["label"] for t in ready["ready"])
            _finish(step, "auto", f"On file and confirmed by you: {names}.")
            _log(state, task_id, step["id"], "auto", f"Documents for “{view['title']}” are on file: {names}.")
            return True
        step.update(status="waiting", evidence="The official list has documents I cannot check from uploads.")
        return False
    if step["id"] == "prefill":
        instance = forms.prefill(state, task_id)
        from_docs, total, fields = forms.filled_counts(instance)
        kind = "official" if forms.is_official(instance) else "practice"
        _finish(step, "auto", f"Filled {from_docs} of {fields} fields from your confirmed documents.")
        _log(state, task_id, step["id"], "auto", f"Prefilled the {kind} form for “{view['title']}” ({from_docs} of {fields} fields from documents).")
        return True
    step["status"] = "waiting"
    return False


def advance(state: dict) -> list[dict]:
    """Run every safe automatic step that is currently possible. Returns fresh task views."""
    views = journey.task_views(state)
    for _ in range(MAX_AUTO_STEPS):
        progressed = False
        for view in views:
            if view["engine_status"] != "ready" or view["status"] == "after":
                record = state.get("execution", {}).get(view["id"])
                if record and record["status"] != "done" and view["engine_status"] != "completed":
                    record["status"] = "paused"       # a corrected answer re-blocked this task; steps are kept
                continue
            record = _record(state, view)
            if record["status"] == "paused":
                record["status"] = "in_progress"
                _log(state, view["id"], "resume", "auto", f"Resumed “{view['title']}”.")
            step = next((s for s in record["steps"] if s["status"] != "done"), None)
            if step is None:
                continue
            if step["status"] == "failed":
                record["status"] = "waiting_you"
                continue
            if step["id"] == "documents" and step["status"] == "waiting":
                step["status"] = "pending"            # re-check after a new upload
            if step["id"] == "prefill" or (step["id"] == "review" and step["status"] != "done"):
                if forms.has_form(view["id"]):
                    instance = forms.prefill(state, view["id"])  # keep the form in sync with newly confirmed documents
                    filled = next((s for s in record["steps"] if s["id"] == "prefill" and s["status"] == "done"), None)
                    if filled:
                        from_docs, _, fields = forms.filled_counts(instance)
                        filled["evidence"] = f"Filled {from_docs} of {fields} fields from your confirmed documents."
                    if step["id"] == "review" and forms.is_official(instance):
                        step["evidence"] = FORM_READY if forms.generated_ready(instance) else ""
            if step["status"] == "waiting":
                record["status"] = "waiting_you"
                continue
            try:
                finished = _run_auto(state, view, step)
            except Exception as exc:                  # provider/internal failure: visible, retryable
                step.update(status="failed", evidence=f"This step failed ({type(exc).__name__}). You can retry it.")
                _log(state, view["id"], step["id"], "failed", f"Step “{step['label']}” failed for “{view['title']}”.")
                finished = False
            record["status"] = "in_progress" if finished else "waiting_you"
            progressed = progressed or finished
        if not progressed:
            break
        views = journey.task_views(state)
    return journey.task_views(state)


def _feeding_documents(service_id: str) -> list[str]:
    """Upload types that can fill the form's required fields."""
    wanted = {f["profile"] for f in forms.field_specs(service_id) if f.get("profile") and f["required"]}
    scored = sorted(((len(wanted & set(spec["fields"])), doc_type) for doc_type, spec in documents.SCHEMAS.items()), reverse=True)
    picked, covered = [], set()
    for count, doc_type in scored:
        gain = (wanted & set(documents.SCHEMAS[doc_type]["fields"])) - covered
        if count and gain and (not picked or len(gain) >= 1 and "full_name" not in gain or not covered):
            picked.append(doc_type)
            covered |= gain
        if len(picked) == 2:
            break
    return picked


def current(state: dict, views: Optional[list[dict]] = None) -> Optional[dict]:
    """The checkpoint the user should deal with next: ``{task, step, prompt, actions}``."""
    views = views if views is not None else journey.task_views(state)
    ar = state.get("lang") == "ar"
    for view in views:
        record = state.get("execution", {}).get(view["id"])
        if not record or view["engine_status"] != "ready" or view["status"] == "after":
            continue
        step = next((s for s in record["steps"] if s["status"] != "done"), None)
        if step is None:
            continue
        detail = view["detail"]
        title = (detail.get("title_ar") or view["title"]) if ar else view["title"]
        channel = " or ".join(detail["channels"][:2]) or "the official channel"
        label = "label_ar" if ar else "label"

        def point(prompt_en, prompt_ar, actions):
            return {"task": view, "step": step, "prompt": prompt_ar if ar else prompt_en, "actions": actions}

        if step["status"] == "failed":
            return point(f"A step failed for “{title}”: {step['label']}. Nothing was sent anywhere.",
                         f"تعذّر تنفيذ خطوة في «{title}». لم يُرسل أي شيء.", [("retry", "Try that step again")])
        if step["id"] == "documents":
            ready = document_readiness(state, view)
            missing = [DOC_TYPES[t][label] for t in ready["missing"]]
            listed = "; ".join(detail["documents"][:5])
            if missing:
                joined = (" و" if ar else " and ").join(missing)
                return point(f"For “{title}” the official page lists: {listed}. Upload your {joined} in the Documents tab and I'll read the "
                             "details for you, or just tell me you have them ready.",
                             f"تذكر الصفحة الرسمية لخدمة «{title}» المستندات التالية: {listed}. ارفع {joined} في تبويب المستندات لأقرأ البيانات، "
                             "أو أخبرني أنها جاهزة لديك.", [("docs_ready", "I have these ready")])
            return point(f"For “{title}” the official page lists: {listed}. Do you have these ready?",
                         f"تذكر الصفحة الرسمية لخدمة «{title}»: {listed}. هل هي جاهزة لديك؟", [("docs_ready", "I have these ready")])
        if step["id"] == "review" and forms.is_official(state.get("forms", {}).get(view["id"]) or forms.prefill(state, view["id"])):
            instance = state["forms"][view["id"]]
            issues = forms.problems(instance)
            if forms.generated_ready(instance):
                return point(f"Download the completed PDF for “{title}” on the Form tab. Check every detail on it, sign and date it "
                             "yourself, then tell me when you've looked it over.",
                             f"النموذج الرسمي لخدمة «{title}» جاهز للتنزيل من تبويب النموذج. راجع كل التفاصيل ووقّعه بنفسك.",
                             [("approve_form", "I've checked the form")])
            if issues:
                return point(f"The official form for “{title}” still needs: {'; '.join(issues[:4])}. Add that on the Form tab, then press "
                             "Generate official PDF.",
                             f"النموذج الرسمي لخدمة «{title}» ما زال ينقصه: {'; '.join(issues[:4])}. أضفه في تبويب النموذج ثم أنشئ الملف.", [])
            return point(f"Everything the official form for “{title}” needs is in. Open the Form tab, check the values and press "
                         "Generate official PDF to get the completed form.",
                         f"اكتملت بيانات النموذج الرسمي لخدمة «{title}». افتح تبويب النموذج وأنشئ ملف PDF.", [("approve_form", "I've checked the form")])
        if step["id"] == "review":
            instance = state.get("forms", {}).get(view["id"]) or forms.prefill(state, view["id"])
            issues = forms.problems(instance)
            from_docs, _, _ = forms.filled_counts(instance)
            if issues and from_docs == 0:
                feeders = [DOC_TYPES[t][label] for t in _feeding_documents(view["id"])]
                joined = (" و" if ar else " and ").join(feeders) or ("مستنداتك" if ar else "documents")
                return point(f"I can prefill a practice form for “{title}” so you can check your details before applying. Upload your {joined} "
                             "in the Documents tab and I'll fill it in, or type the details on the Form tab.",
                             f"أستطيع تعبئة نموذج تجريبي لخدمة «{title}» لتراجع بياناتك قبل التقديم. ارفع {joined} في تبويب المستندات وسأعبّئه لك، "
                             "أو اكتب البيانات في تبويب النموذج.", [])
            if issues:
                return point(f"I prefilled the practice form for “{title}” from your documents. It still needs: {'; '.join(issues[:4])}. "
                             "Add that on the Form tab, then approve it.",
                             f"عبّأت النموذج التجريبي لخدمة «{title}» من مستنداتك. ما زال ينقصه: {'; '.join(issues[:4])}. أضفه في تبويب النموذج ثم اعتمده.",
                             [("approve_form", "Approve the form")])
            return point(f"The practice form for “{title}” is complete. Have a look on the Form tab and approve it when it's right.",
                         f"النموذج التجريبي لخدمة «{title}» مكتمل. راجعه في تبويب النموذج واعتمده إن كان صحيحاً.", [("approve_form", "Approve the form")])
        if step["id"] == "practice_submit":
            return point(f"Want a practice submission for “{title}”? It's a simulation: nothing is sent to {detail['provider']}.",
                         f"هل تريد تقديماً تجريبياً لخدمة «{title}»؟ هذه محاكاة فقط ولا يُرسل شيء إلى الجهة.",
                         [("practice_submit", "Run practice submission"), ("skip_practice", "Skip the practice run")])
        if step["id"] == "payment":
            fee = f" The official page lists: {detail['fees']}." if detail["fees"] else ""
            return point(f"Payment checkpoint for “{title}”.{fee} I never take or start payments: you pay on {channel} when you submit. OK to continue?",
                         f"نقطة الدفع لخدمة «{title}». لا أستلم ولا أبدأ أي مدفوعات: تدفع بنفسك عبر القناة الرسمية عند التقديم. هل نتابع؟",
                         [("paid", "Understood, I'll pay there")])
        if step["id"] == "official":
            specific = detail["fees"] and not detail["fees"].startswith("A fee applies") and not forms.has_form(view["id"])
            fee = f" Fee on the official page: {detail['fees'].rstrip('.')}." if specific else ""
            link = f" ([open it]({detail['apply_url']}))" if detail.get("apply_url") else ""
            return point(f"Over to you for “{title}”: submit it on {channel}{link}.{fee} Tell me when it's done and I'll unlock what depends on it.",
                         f"الآن دورك في «{title}»: قدّم الطلب عبر القناة الرسمية{link}. أخبرني عند الانتهاء لأفتح الخطوات المعتمدة عليه.",
                         [("official_done", "I've submitted it officially")])
    return None


def perform(state: dict, action: str) -> str:
    """Apply a user decision at the current checkpoint. Returns a short message for the chat."""
    point = current(state)
    if point is None:
        return "There is nothing waiting for your approval right now."
    view, step = point["task"], point["step"]
    task_id, title = view["id"], view["title"]
    allowed = {a for a, _ in point["actions"]}
    if action not in allowed:
        return f"That doesn't apply to the current step ({step['label']} for “{title}”)."
    if action == "retry":
        step.update(status="pending", evidence="")
        _log(state, task_id, step["id"], "user", f"You asked to retry “{step['label']}”.")
        advance(state)
        return f"Retried “{step['label']}”."
    if action == "docs_ready":
        _finish(step, "user_reported", "You confirmed you have the listed documents ready.")
        _log(state, task_id, step["id"], "user_reported", f"You confirmed the documents for “{title}” are ready.")
        message = "Noted, documents ready."
    elif action == "approve_form":
        instance = state.get("forms", {}).get(task_id) or forms.prefill(state, task_id)
        issues = forms.problems(instance)
        if issues:
            return "The form isn't complete yet: " + "; ".join(issues[:4]) + ". Fill these in on the Form tab first."
        instance["status"] = "approved"
        kind = "official" if forms.is_official(instance) else "practice"
        _finish(step, "user_approved", "You reviewed and approved the prepared form." + (f" {FORM_READY}" if forms.generated_ready(instance) else ""))
        _log(state, task_id, step["id"], "user_approved", f"You approved the {kind} form for “{title}”.")
        message = "Form approved." if kind == "practice" else "Noted, you've checked the official form. Download it from the Form tab whenever you need it."
    elif action == "practice_submit":
        instance = state["forms"][task_id]
        try:
            result = PROVIDERS["mock_portal"].submit(instance)
        except Exception as exc:
            step.update(status="failed", evidence=f"The practice portal failed ({type(exc).__name__}). Nothing was sent.")
            _log(state, task_id, step["id"], "failed", f"Practice submission for “{title}” failed; nothing was sent.")
            state["execution"][task_id]["status"] = "waiting_you"
            return f"The practice submission for “{title}” failed. Nothing was sent anywhere. You can retry."
        instance.update(status="simulated", reference=result["reference"])
        _finish(step, "simulated", f"Simulated only. Practice reference {result['reference']}. Nothing was sent to the agency.")
        _log(state, task_id, step["id"], "simulated", f"Practice submission for “{title}” done (reference {result['reference']}). Not an official submission.")
        message = f"Practice submission done (reference {result['reference']}). This was a simulation, not an official submission."
    elif action == "skip_practice":
        _finish(step, "skipped", "You skipped the practice run.")
        _log(state, task_id, step["id"], "user", f"You skipped the practice submission for “{title}”.")
        message = "Skipped the practice run."
    elif action == "paid":
        _finish(step, "user_acknowledged", "You confirmed you will pay on the official channel. Tayseer did not take or start any payment.")
        _log(state, task_id, step["id"], "user_acknowledged", f"Payment checkpoint for “{title}”: you will pay on the official channel. No payment was made here.")
        message = "Understood. No payment was made here."
    elif action == "official_done":
        _finish(step, "user_reported", "You reported submitting this on the official channel. Not independently verified.")
        state["execution"][task_id]["status"] = "done"
        journey.complete_task(state, task_id, "user_reported")
        _log(state, task_id, step["id"], "user_reported", f"You reported completing “{title}” on the official channel.")
        message = f"Marked “{title}” as completed (your report, not verified by the agency)."
    else:
        return "I didn't recognise that action."
    advance(state)
    return message


def progress(state: dict, views: Optional[list[dict]] = None) -> dict:
    views = views if views is not None else journey.task_views(state)
    counts = {"total": len(views), "user_reported": 0, "already_done": 0, "externally_verified": 0, "simulated": 0, "pending": 0}
    for view in views:
        mode = view["completion"]
        record = state.get("execution", {}).get(view["id"]) or {}
        practised = any(s["id"] == "practice_submit" and s.get("mode") == "simulated" for s in record.get("steps", []))
        if mode in ("user_reported", "already_done", "externally_verified"):
            counts[mode] += 1
        else:
            counts["pending"] += 1
            if practised:
                counts["simulated"] += 1
    counts["completed"] = counts["user_reported"] + counts["already_done"] + counts["externally_verified"]
    return counts
