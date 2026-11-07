"""Regressions for the interfaces and persistence added independently on main."""
def test_both_execution_modules_and_databases_coexist(tmp_path, monkeypatch):
    from execution.store import Repository
    import workflow_execution
    import storage
    path = tmp_path / "combined.sqlite3"
    monkeypatch.setenv("QATARONE_DB", str(path))
    repo = Repository(path)
    journey_id, token = repo.create_journey({"goals": []})
    key = storage.new_key()
    assert storage.save_journey({"journey_key": key, "goals": []})
    assert storage.load_journey(key)["goals"] == []
    assert repo.load(journey_id, token)
    assert callable(workflow_execution.current)
    assert storage.delete_journey(key)
    assert repo.load(journey_id, token)


def test_connected_and_previous_gradio_contracts_remain_available(monkeypatch):
    monkeypatch.setenv("QATARONE_SKIP_HEALTH", "1")
    import app
    import legacy_app
    import inspect
    assert list(inspect.signature(app.respond).parameters)[:2] == ["message", "state"]   # + optional demo profile
    assert len(inspect.signature(legacy_app.respond).parameters) == 4
    assert app.ENTER_TO_SEND == legacy_app.ENTER_TO_SEND
