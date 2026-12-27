"""A stand-in for the Claude API on this computer: free, offline, and it records what it is sent."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic

from health_advisor.assistant import Assistant


class FakeClaude:
    def __init__(self):
        self.requests, self.text, self.mode, self.pause = [], "Hello **there**. How long has it hurt?", "ok", 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, status, body, kind="application/json"):
                self.send_response(status)
                self.send_header("content-type", kind)
                self.end_headers()
                self.wfile.write(body.encode())

            def do_GET(self):
                if fake.mode in ERRORS:
                    return self.fail()
                self.send(200, json.dumps({"id": "claude-opus-5-6", "type": "model", "display_name": "x", "created_at": "2026-01-01T00:00:00Z"}))

            def fail(self):
                status, kind, message = ERRORS[fake.mode]
                self.send(status, json.dumps({"type": "error", "error": {"type": kind, "message": message}}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                fake.requests.append(body)
                if fake.mode in ERRORS:
                    return self.fail()
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()

                def event(name, **data):
                    self.wfile.write(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode())
                    self.wfile.flush()
                event("message_start", message={"id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": body["model"],
                                                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})
                event("content_block_start", index=0, content_block={"type": "text", "text": ""})
                words = fake.text.split(" ")
                for i, word in enumerate(words):
                    if fake.mode == "broken" and i == 2:
                        return event("error", error={"type": "overloaded_error", "message": "Overloaded"})
                    event("content_block_delta", index=0, delta={"type": "text_delta", "text": word + " " * (i < len(words) - 1)})
                    time.sleep(fake.pause)
                event("content_block_stop", index=0)
                event("message_delta", delta={"stop_reason": "refusal" if fake.mode == "refusal" else "end_turn", "stop_sequence": None},
                      usage={"output_tokens": 9})
                event("message_stop")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def assistant(self):
        return Assistant(anthropic.Anthropic(api_key="test", base_url=self.url, max_retries=0, timeout=10))


ERRORS = {
    "signin": (401, "authentication_error", "invalid x-api-key"),
    "credit": (400, "invalid_request_error", "Your credit balance is too low to access the Anthropic API."),
    "busy": (429, "rate_limit_error", "slow down"),
    "down": (529, "overloaded_error", "Overloaded"),
    "error": (404, "not_found_error", "model not found"),
}
