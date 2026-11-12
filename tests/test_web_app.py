"""LinkedOut Loud page: API of app/server.py (free modes only, no endpoint call)."""

import pytest
from fastapi.testclient import TestClient

from app import generation, monitoring
from app.presentation import split_hashtags


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(generation, "MOCK_DELAY_SECONDS", 0)
    monkeypatch.setattr(monitoring, "client", lambda: None)  # never send to Langfuse from tests
    from app.server import app

    return TestClient(app)


def test_split_hashtags_only_splits_a_final_hashtag_line():
    assert split_hashtags("Lesson.\n\nGrowth.\n\n#Leadership #Coffee") == ("Lesson.\n\nGrowth.", "#Leadership #Coffee")
    assert split_hashtags("One #inline tag here.") == ("One #inline tag here.", "")
    assert split_hashtags("#OnlyTags") == ("#OnlyTags", "")


def test_config_gives_starters_and_initial_post(client):
    data = client.get("/api/config").json()
    assert data["mode"] in {"echo", "mock", "endpoint"}
    assert data["starters"] and {"label", "fact"} <= set(data["starters"][0])
    assert data["initial"]["body"] and 0 <= data["initial"]["hype"] <= 100


def test_generate_rejects_invalid_facts_without_calling_the_model(client, monkeypatch):
    monkeypatch.setattr(generation, "generate", lambda fact: pytest.fail("model called"))
    assert client.post("/api/generate", json={"fact": "   "}).status_code == 422
    assert client.post("/api/generate", json={"fact": "word " * 31}).status_code == 422


def test_generate_echo_mode(client, monkeypatch):
    monkeypatch.setattr(generation, "ECHO_MODE", True)
    data = client.post("/api/generate", json={"fact": "  I missed my train.  "}).json()
    assert data["post"] == "[echo] I missed my train."
    assert data["typedFact"] == "I missed my train." and data["demo"] is False


def test_generate_mock_mode_flags_the_closest_test_fact(client, monkeypatch):
    monkeypatch.setattr(generation, "ECHO_MODE", False)
    monkeypatch.setattr(generation, "MOCK_MODE", True)
    data = client.post("/api/generate", json={"fact": "My dog brought a pinecone inside."}).json()
    assert data["demo"] is True and data["fact"] in {s["fact"] for s in generation.SAMPLE_POSTS}


def test_home_page_and_assets_are_served(client):
    assert "Your boring sentence" in client.get("/").text
    for asset in ("avatar.png", "halftone-tile.png", "yellow-plastic.png"):
        assert client.get(f"/home/{asset}").status_code == 200


def test_feedback_endpoint_validates_the_kind(client):
    assert client.post("/api/feedback", json={"traceId": "t", "kind": "liked"}).status_code == 422
    assert client.post("/api/feedback", json={"traceId": "t", "kind": "copied"}).json() == {"recorded": False}
