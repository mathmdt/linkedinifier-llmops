"""Session 4 - Tests of the endpoint client and of the registration helpers (no GCP call)."""

import pytest

from app import endpoint_client
from scripts.register_model_with_custom_handler import split_gcs_uri


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class FakeSession:
    def __init__(self, payload: dict, captured: dict) -> None:
        self.payload, self.captured = payload, captured

    def post(self, url, json, timeout):
        self.captured.update(url=url, body=json, timeout=timeout)
        return FakeResponse(self.payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"predictions": [{"response": "Missing my train taught me patience. #mindset"}]},
        {"predictions": {"predictions": [{"response": "Missing my train taught me patience. #mindset"}]}},
    ],
)
def test_predict_parses_response(monkeypatch, payload):
    captured = {}
    monkeypatch.setattr(endpoint_client, "get_session", lambda: FakeSession(payload, captured))

    assert endpoint_client.predict("I missed my train.") == "Missing my train taught me patience. #mindset"
    assert captured["url"].endswith(":predict")
    assert captured["body"]["instances"] == [{"message": "I missed my train."}]
    assert captured["body"]["parameters"]["max_new_tokens"] == 400


def test_predict_retries_once_on_dropped_connection(monkeypatch):
    calls = []

    class FlakySession:
        def post(self, url, json, timeout):
            calls.append(url)
            if len(calls) == 1:
                raise endpoint_client.requests.ConnectionError("Remote end closed connection without response")
            return FakeResponse({"predictions": [{"response": "Post."}]})

    monkeypatch.setattr(endpoint_client, "get_session", FlakySession)
    assert endpoint_client.predict("I missed my train.") == "Post."
    assert len(calls) == 2


def test_split_gcs_uri():
    assert split_gcs_uri("gs://bucket/a/b/model/") == ("bucket", "a/b/model")
    with pytest.raises(ValueError):
        split_gcs_uri("/local/path")
