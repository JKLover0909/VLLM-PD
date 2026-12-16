from fastapi.testclient import TestClient


def test_workspace_config_only_exposes_public_capabilities(monkeypatch):
    from src.api import main
    monkeypatch.setattr(main.config, 'WORK_AGENT_ENABLED', False)
    response = TestClient(main.app).get('/ui/config')
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {'chat', 'work_agent', 'password_auth'}
    assert data['work_agent'] == {'enabled': False, 'models': [], 'mms_tools': False}
    assert data['chat'] == main.chat_stream.capabilities()
    monkeypatch.setattr(main.config, 'WORK_AGENT_ENABLED', True)
    enabled = TestClient(main.app).get('/ui/config').json()
    assert enabled['work_agent']['models'] == main.work_agent.WORK_MODELS
    assert all(set(m) == {'id', 'label'} for m in enabled['work_agent']['models'])


def test_profile_for_workspace_is_minimal(monkeypatch):
    from src.api import main
    public = {"id": "999999", "name": "Demo", "company_email": "user@example.test", "department": "Synthetic"}
    monkeypatch.setattr(main.employee_directory, "lookup", lambda _: {**public, "birth_date": "private"})
    assert main._workspace_employee(public["id"]) == public


def test_only_one_google_router_registered():
    from src.api import main
    assert sum(route.path == "/auth/google/config" for route in main.app.routes if hasattr(route, "path")) <= 1
