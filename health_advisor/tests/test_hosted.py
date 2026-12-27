"""The public website keeps nothing on its server: the page carries the chat."""

import json
import os
import shutil
import subprocess
import sys
import tomllib

import pytest
from fastapi.testclient import TestClient

from health_advisor import server
from health_advisor.paths import DATA, PACKAGE, PROJECT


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


def test_starts_when_vercel_gets_only_this_folder(tmp_path):
    task = shutil.copytree(PACKAGE, tmp_path / "task", ignore=shutil.ignore_patterns("__pycache__", "tests", "e5"))
    shutil.copytree(DATA / "e5", task / "hosted" / "data" / "e5")
    code = ("from app import app; from fastapi.testclient import TestClient\n"
            "with TestClient(app, base_url='https://x.example') as c:\n"
            "    r = c.post('/api/chat', json={'lang': 'en', 'message': 'I have a cough'}); print(c.get('/').status_code, 'memory' in r.json())")
    env = {**os.environ, "VERCEL": "1", "PYTHONPATH": ""}
    done = subprocess.run([sys.executable, "-c", code], cwd=task, env=env, capture_output=True, text=True)
    assert done.stdout.strip() == "200 True", done.stderr[-1500:]


def test_a_failed_start_says_why(monkeypatch):
    monkeypatch.setattr(server, "HOSTED", True)
    monkeypatch.setattr(server, "load_models", lambda: 1 / 0)
    monkeypatch.setattr(server, "parts", dict(server.parts))
    with TestClient(server.app, base_url="https://health.example") as c:
        r = c.get("/")
    assert r.status_code == 503 and "ZeroDivisionError" in r.json()["reason"]


def test_both_vercel_settings_files_agree():
    outer, inner = (tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8")) for folder in (PROJECT, PACKAGE))
    assert outer["project"] == inner["project"]
    assert (PROJECT / ".python-version").read_text() == (PACKAGE / ".python-version").read_text()
