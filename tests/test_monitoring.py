"""Session 5 - Langfuse monitoring (app/monitoring.py), with a fake client: nothing is sent."""

from contextlib import contextmanager

import pytest

from app import generation, monitoring


class FakeObservation:
    def __init__(self, log, kwargs):
        self.log, self.kwargs = log, kwargs

    def update(self, **kwargs):
        self.log.append(("update", kwargs))


class FakeLangfuse:
    def __init__(self):
        self.log = []

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        self.log.append(("observation", kwargs))
        yield FakeObservation(self.log, kwargs)

    def get_current_trace_id(self):
        return "trace-1"

    def create_score(self, **kwargs):
        self.log.append(("score", kwargs))


@pytest.fixture
def fake(monkeypatch):
    lf = FakeLangfuse()
    monkeypatch.setattr(monitoring, "client", lambda: lf)
    monkeypatch.setattr(generation, "ECHO_MODE", True)
    return lf


def test_disabled_without_keys_falls_back_to_plain_generation(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(monitoring, "_client", None)
    monkeypatch.setattr(generation, "ECHO_MODE", True)
    assert not monitoring.enabled()
    assert monitoring.traced_generate("I missed my train.", "page") == ("I missed my train.", "[echo] I missed my train.", None)
    assert monitoring.record_feedback("trace-1", "copied") is False
    monitoring.record_rejected("", "page")  # no error


def test_generation_is_traced_with_output_metadata_and_hype_score(fake):
    shown, post, trace_id = monitoring.traced_generate("I missed my train.", "chat", "session-1")
    assert (shown, trace_id) == ("I missed my train.", "trace-1")
    kinds = [kind for kind, _ in fake.log]
    assert kinds == ["observation", "update", "score"]
    observation, update, score = (kwargs for _, kwargs in fake.log)
    assert observation["as_type"] == "generation" and observation["input"] == {"fact": "I missed my train."}
    assert observation["metadata"] == {"interface": "chat", "mode": "echo"}
    assert update["output"] == post and update["metadata"]["demo"] is False and "latency_s" in update["metadata"]
    assert score["name"] == "hype" and score["trace_id"] == "trace-1" and 0 <= score["value"] <= 100


def test_errors_are_marked_and_raised(fake, monkeypatch):
    def broken(fact):
        raise RuntimeError("endpoint down")

    monkeypatch.setattr(generation, "generate", broken)
    with pytest.raises(RuntimeError):
        monitoring.traced_generate("I missed my train.", "page")
    update = fake.log[1][1]
    assert update["level"] == "ERROR" and "endpoint down" in update["status_message"]
    assert not [kind for kind, _ in fake.log if kind == "score"]


def test_feedback_only_accepts_known_scores(fake):
    assert monitoring.record_feedback("trace-1", "copied") is True
    assert monitoring.record_feedback("trace-1", "liked") is False
    assert monitoring.record_feedback(None, "remixed") is False
    assert fake.log == [("score", {"name": "copied", "value": 1, "trace_id": "trace-1", "data_type": "BOOLEAN"})]


def test_rejected_input_is_a_warning(fake):
    monitoring.record_rejected("word " * 40, "page")
    kwargs = fake.log[0][1]
    assert kwargs["level"] == "WARNING" and kwargs["metadata"]["words"] == 40
