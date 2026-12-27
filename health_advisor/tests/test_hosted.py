"""The public website keeps nothing on its server: the page carries the chat."""

import json

import pytest
from fastapi.testclient import TestClient

from health_advisor import server


@pytest.fixture(scope="module")
def site():
    before, server.HOSTED = server.HOSTED, True
    with TestClient(server.app, base_url="https://health.example") as c:
        yield c
    server.HOSTED = before


def ask(site, message, memory=None, **more):
    kept = len(server.chats)
    r = site.post("/api/chat/stream", json={"lang": "en", "message": message, "memory": memory, **more})
    assert r.status_code == 200 and len(server.chats) == kept
    return json.loads(r.text)["reply"]


def test_a_whole_check_works_without_server_memory(site):
    r = ask(site, "I have a fever and a headache", patient={"age": 28, "sex": 1, "since": "since_days"})
    for _ in range(10):
        if r.get("kind") == "result":
            break
        r = ask(site, "yes", r["memory"])
    assert r["kind"] == "result" and r["results"] and dict(r["case"])["Age"] == "28"
    assert ask(site, "explain_result", r["memory"])["messages"][0]
    assert ask(site, "I also have a cough", r["memory"])["progress"]


@pytest.mark.parametrize("memory", [{"stage": "asking", "asked": ["nonsense"], "known": 5}, {"last": "x"}, {"stage": "asking"},
                                    {"text": "x" * 50000}, {"stage": "sex", "known": {"nope": 1}}])
def test_damaged_memory_does_not_break_the_site(site, memory):
    assert ask(site, "I have a cough", memory)["messages"]


def test_emergency_and_claude_on_the_site(site):
    assert ask(site, "I have chest pain and I can't breathe", ai=True)["kind"] == "emergency"
    assert "mode" not in ask(site, "I feel bad", ai=True)             # never Claude
    assert site.post("/api/assistant").json()["problem"]


def test_other_websites_are_refused(site):
    body = {"lang": "en", "message": "hello"}
    assert site.post("/api/chat", json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert site.post("/api/chat", json=body, headers={"Origin": "https://health.example"}).status_code == 200
