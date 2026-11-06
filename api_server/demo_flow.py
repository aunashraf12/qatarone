"""Executable API acceptance walkthrough: ``python -m api_server.demo_flow``.

Runs in-process (FastAPI TestClient, demo verification mode, fixture data), so
it needs no running server, network or Hugging Face token. Pass ``--base-url
http://127.0.0.1:8000`` to run the same flow against a live server instead
(start it with ``QATARONE_DEMO_MODE=true`` to see synthetic blocking rules).
"""
from __future__ import annotations

import sys
from typing import Any

MESSAGE = ("I recently arrived in Qatar for work, rented an apartment, need to get my residency sorted "
           "and want to register a car.")


def _client(argv: list[str]):
    if "--base-url" in argv:
        import httpx
        return httpx.Client(base_url=argv[argv.index("--base-url") + 1], timeout=10)
    from fastapi.testclient import TestClient

    from .config import Settings
    from .main import create_app
    return TestClient(create_app(Settings(demo_mode=True)))


def _post(client, path: str, body: dict[str, Any]) -> dict[str, Any]:
    response = client.post(path, json=body)
    if response.status_code != 200:
        raise SystemExit(f"{path} failed: {response.status_code} {response.text}")
    return response.json()


def _transition(client, graph: dict, action: dict) -> dict:
    return _post(client, "/api/v1/journeys/transition", {"state": graph["state"], "action": action})


def _statuses(graph: dict) -> dict[str, str]:
    return {n["id"]: n["data"]["status"] for n in graph["nodes"]}


def main(argv: list[str]) -> dict:
    client = _client(argv)
    print("1. POST /journeys/from-message")
    result = _post(client, "/api/v1/journeys/from-message", {"message": MESSAGE})
    graph = result["graph"]
    print("   goals:", result["extraction"]["intents"], "| facts:", result["extraction"]["facts"])
    print("   policy:", result["policy"]["mode"], "-", result["policy"]["notice"])
    print("   summary:", graph["summary"])

    question = graph["questions"][0]
    print(f"2. Missing fact: {question['fact_id']} -> \"{question['text']}\"")

    print("3. POST /journeys/transition update_facts {residency.has_qid: false}")
    result = _transition(client, graph, {"type": "update_facts", "facts": {question["fact_id"]: False}})
    graph = result["graph"]
    for change in result["status_changes"]:
        print(f"   {change['task_id']}: {change['previous_status']} -> {change['status']}")
    print("   ready now:", graph["ready_task_ids"])

    print("4. Complete prerequisites (medical exam, biometrics)")
    for task_id in ("syn.residency.medical_exam", "syn.residency.biometrics"):
        result = _transition(client, graph, {"type": "complete_task", "task_id": task_id})
        graph = result["graph"]
        for change in result["status_changes"]:
            print(f"   {change['task_id']}: {change['previous_status']} -> {change['status']}")
    assert _statuses(graph)["syn.residency.permit_issuance"] == "ready", "dependent task should be ready"

    print("5. Evidence and verification labels are preserved")
    print("   sources:", [s["id"] for s in graph["sources"]])
    print("   warnings:", sorted({w["code"] for w in graph["warnings"]}))
    return graph


if __name__ == "__main__":
    main(sys.argv[1:])
