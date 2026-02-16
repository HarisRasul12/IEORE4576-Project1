from fastapi.testclient import TestClient


def test_health_endpoint(monkeypatch):
    monkeypatch.setenv("CHATBOT_PROVIDER", "local_cpu")
    from domain_qa_chatbot.app import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "provider" in body
    assert "index_loaded" in body
