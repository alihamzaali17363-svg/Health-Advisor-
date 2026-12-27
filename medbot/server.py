"""Local web server. Usage: python -m medbot.server  then open http://127.0.0.1:8000

Listens on this computer only. Chats live in memory and are never saved or logged.
"""

import json
import os
import secrets
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import heart
from .assistant import Assistant, Unavailable
from .dialogue import MedBot, load_language
from .paths import PACKAGE

MAX_CHATS = 200
HOSTS = {"127.0.0.1", "localhost", "testserver"}
chats = OrderedDict()
lock = threading.Lock()          # for the list of chats only; each chat has its own
parts = {"assistant": Assistant()}


@asynccontextmanager
async def lifespan(_):
    import joblib

    from .embedder import embed
    from .paths import MODELS

    parts["bot"] = MedBot()
    parts["heart"] = joblib.load(MODELS / "heart.joblib")
    embed(["warm up"])
    yield


app = FastAPI(title="Health Advisor", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def local_only(request: Request, call_next):
    # Refuse other host names, so a website cannot reach the server through DNS tricks.
    # Also refuse requests made by other websites: replies from Claude cost money.
    origin = request.headers.get("origin")
    if request.url.hostname not in HOSTS or (origin and urlsplit(origin).hostname not in HOSTS):
        return JSONResponse({"detail": "forbidden"}, 403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
    response.headers["Cache-Control"] = "no-store"
    return response


class Patient(BaseModel):
    age: int | None = Field(None, ge=0, le=120)
    sex: int | None = Field(None, ge=0, le=1)
    since: str | None = Field(None, pattern="^since_(today|days|week|weeks)$")


class ChatIn(BaseModel):
    message: str = Field(max_length=2000)
    lang: str = Field(pattern="^(en|ur)$")
    chat: str | None = None
    ai: bool = False
    patient: Patient | None = None


def plain(reply):
    """A built-in reply as text, for the history that Claude reads."""
    lines = reply["messages"] + [reply.get("passage") or ""] + [r["name"] for r in reply.get("results", []) + reply.get("also", [])]
    return "\n".join(filter(None, lines + reply.get("end", []))) or "..."


def answer(body):
    """The built-in reply, plus what Claude needs to write a better one."""
    with lock:
        key = body.chat if body.chat in chats else secrets.token_urlsafe(16)
        talk = chats.setdefault(key, {"state": MedBot.new_state(body.lang), "history": [], "lock": threading.Lock()})
        chats.move_to_end(key)
        while len(chats) > MAX_CHATS:
            chats.popitem(last=False)
    bot = parts["bot"]
    with talk["lock"]:
        state = talk["state"]
        state["lang"] = body.lang
        reply = {"chat": key, **bot.reply(state, body.message, body.patient and body.patient.model_dump())}
        text = "Please explain my result in simple words." if body.message == "explain_result" else body.message.strip() or "?"
        talk["history"].append({"role": "user", "content": text})
        history = list(talk["history"])
        talk["history"].append({"role": "assistant", "content": plain(reply)})
        slot = len(talk["history"]) - 1
        data = bot.facts(state, body.message) if body.ai and reply.get("ai") else None
    return talk, slot, history, data, reply


@app.post("/api/chat")
def chat(body: ChatIn):
    return answer(body)[-1]


@app.post("/api/chat/stream")
def chat_stream(body: ChatIn):
    """One JSON object per line: {"text"} pieces from Claude, then {"reply"}. {"restart"} withdraws the pieces."""
    talk, slot, history, data, reply = answer(body)

    def lines():
        final = dict(reply)
        if data is not None:
            facts, source = data
            pieces = []
            try:
                for piece in parts["assistant"].stream(history, facts):
                    pieces.append(piece)
                    yield {"text": piece}
                final.update(messages=["".join(pieces)], mode="ai", source=source, passage=None, kind=None, suggestions=None)
                talk["history"][slot] = {"role": "assistant", "content": final["messages"][0]}
            except Unavailable as error:
                final.update(mode="offline", reason=str(error))
                if pieces:
                    yield {"restart": True}
        yield {"reply": final}
    return StreamingResponse((json.dumps(x, ensure_ascii=False) + "\n" for x in lines()), media_type="application/x-ndjson")


@app.post("/api/assistant")
def assistant_check():
    """Can Claude be used? Sends no chat text."""
    return {"problem": parts["assistant"].check()}


@app.delete("/api/chat/{key}")
def forget(key: str):
    with lock:
        chats.pop(key, None)
    return {"ok": True}


@app.post("/api/heart")
def heart_check(values: dict[str, float | str | None]):
    try:
        return heart.predict(values, parts["heart"])
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@app.get("/api/language/{lang}")
def language(lang: str):
    if lang not in ("en", "ur"):
        raise HTTPException(404)
    data = load_language(lang)
    return {"ui": data["ui"], "more": data["text"]["learn_more"],
            "since": {k: data["text"][k] for k in ("since_today", "since_days", "since_week", "since_weeks")},
            "limits": heart.LIMITS, "home": heart.HOME_FIELDS}


@app.get("/")
def page():
    return FileResponse(PACKAGE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=PACKAGE / "static"), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("MEDBOT_PORT", 8000))
    print(f"Health Advisor is starting at http://127.0.0.1:{port}  (Ctrl+C stops it)")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
