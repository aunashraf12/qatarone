"""Auditable, conditional government-service workflows.

These are navigation/checklist aids, not claims of eligibility or transaction completion.
"""
from knowledge import get_service, get_knowledge_base

INTENTS = ("move_home", "new_health_card", "change_health_center", "catalog_service", "unsupported")
YES_NO = (True, False, None)

FIELDS = {
    "renting": "Are you renting your new home, rather than buying/owning it?",
    "lease_authenticated": "If renting, has the new tenancy contract been authenticated?",
    "utilities_arranged": "Are the new home's electricity and water arrangements already confirmed?",
    "valid_qid_one_year": "For the Nar'aakom e-service: is your QID valid for at least one year? (No number needed)",
    "has_health_card": "Do you already have a valid PHCC health card?",
    "has_address_proof": "Do you have an address document such as a lease or Kahramaa bill?",
    "age_18_plus": "Are you 18 or older?",
}


def new_state():
    return {"intent": None, "facts": {}, "asked": [], "last_question": None}


def get_missing_question(state):
    intent = state.get("intent")
    facts = state.get("facts", {})
    if intent == "move_home":
        order = ["renting", "lease_authenticated", "utilities_arranged"]
    elif intent == "new_health_card":
        order = ["valid_qid_one_year"]
    elif intent == "change_health_center":
        order = ["has_health_card", "valid_qid_one_year", "has_address_proof", "age_18_plus"]
    else:
        return None, None
    for field in order:
        if field == "lease_authenticated" and facts.get("renting") is False:
            continue
        if field not in facts:
            return field, FIELDS[field]
    return None, None


def item(title, detail, source_id, condition="Review"):
    source = get_service(source_id)
    return {"id": source_id, "title": title, "detail": detail, "status": condition,
            "url": source["service_url"], "source_url": source["source_url"], "agency": source["agency"]}


def make_plan(state):
    intent = state.get("intent")
    facts = state.get("facts", {})
    steps = []
    if intent == "catalog_service":
        kb = get_knowledge_base()
        for sid in state.get("selected_service_ids", []):
            source = get_service(sid)
            detail = source["summary"] or "Review the official service page for the published procedure."
            if source["requirements"]:
                detail += " Published requirements: " + "; ".join(source["requirements"])
            dependencies = kb.get_dependencies(sid)
            for dependency in dependencies:
                if dependency["blocking"] and dependency["verification_status"] == "reviewed":
                    qualifier = "Conditional prerequisite" if dependency.get("condition") else "Published prerequisite"
                    detail += f" {qualifier}: {dependency['explanation']}"
                    if dependency.get("condition"):
                        detail += " Applies when: " + dependency["condition"] + "."
            if source.get("unknown_fields"):
                detail += " Not published or unknown: " + ", ".join(source["unknown_fields"]) + "."
            detail += " " + " ".join(source.get("caveats", []))
            steps.append(item(source["title"], detail.strip(), sid, "Review official guidance"))
        return steps
    if intent == "move_home":
        steps.append(item("Review or update your National Address",
                          "Review the MOI National Address change/registration guidance for your new home.",
                          "moi_national_address", "Review"))
        if facts.get("utilities_arranged") is True:
            steps.append(item("Confirm your Kahramaa account details",
                              "You've indicated utilities are arranged. Confirm the account applies to your new premises.",
                              "kahramaa_moving", "Confirm"))
        else:
            detail = "Check the moving-to-new-premises procedure and applicable documentation with Kahramaa."
            if facts.get("renting") is True and facts.get("lease_authenticated") is False:
                detail += " Your lease may need authentication before a renter application; check the official requirements."
            if facts.get("renting") is True and facts.get("lease_authenticated") is True:
                detail += " You said your lease is authenticated; verify the remaining renter documents."
            steps.append(item("Review Kahramaa moving arrangements", detail,
                              "kahramaa_moving", "May need action"))
        steps.append(item("Check whether your PHCC health center should change",
                          "This is optional: if you have a health card and need to change the assigned center after moving, review PHCC's address-based criteria.",
                          "phcc_change_center", "Optional"))
    elif intent == "new_health_card":
        if facts.get("valid_qid_one_year") is False:
            detail = "The published Nar'aakom eligibility lists QID validity of at least one year. Confirm alternatives or eligibility directly with PHCC."
            status = "Check eligibility"
        else:
            detail = "Review the Nar'aakom application, current documents, payment and collection guidance on PHCC's official page."
            status = "Review"
        steps.append(item("Request a new PHCC health card", detail, "phcc_health_card", status))
    elif intent == "change_health_center":
        blockers = []
        for field, reason in [
            ("has_health_card", "valid health card"),
            ("valid_qid_one_year", "QID valid for at least one year"),
            ("has_address_proof", "proof of residential address"),
            ("age_18_plus", "applicant aged 18 or older"),
        ]:
            if facts.get(field) is False:
                blockers.append(reason)
        if blockers:
            detail = "The published online service specifies: " + ", ".join(blockers) + ". Check your options with PHCC before applying."
            status = "Check eligibility"
        else:
            detail = "Review PHCC's conditions and request the change using Nar'aakom. Your assigned center depends on residency address and PHCC policy."
            status = "Review"
        steps.append(item("Change your PHCC health center", detail, "phcc_change_center", status))
    return steps
