#!/usr/bin/env python3
"""Loopback-only Four Seats relay. No key persistence, no redirects, fixed free route."""
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError
from pathlib import Path

HOST = "127.0.0.1:8765"
URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None
OPENER = build_opener(NoRedirect())

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).resolve().parent), **kwargs)
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()
    def reply(self, status, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_POST(self):
        if self.path != "/api/inky" or self.headers.get("Host") != HOST or self.headers.get("Origin") != "http://" + HOST:
            return self.reply(403, {"error":"Loopback same-origin requests only"})
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer ") or len(auth) > 4096:
            return self.reply(401, {"error":"Missing bearer key"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 65536: raise ValueError()
            obj = json.loads(self.rfile.read(n))
            assert set(obj) == {"model","messages","temperature","max_tokens","reasoning_effort"}
            assert obj["model"] == MODEL and obj["max_tokens"] == 1024
            assert obj["temperature"] == 0 and obj["reasoning_effort"] == 0.1
            assert isinstance(obj["messages"], list) and len(obj["messages"]) == 1
            msg = obj["messages"][0]
            assert set(msg) == {"role","content"} and msg["role"] == "user" and isinstance(msg["content"], str)
        except (ValueError, TypeError, KeyError, AssertionError):
            return self.reply(400, {"error":"Invalid request"})
        try:
            req = Request(URL, data=json.dumps(obj).encode("utf-8"), headers={"Authorization":auth,"Content-Type":"application/json"}, method="POST")
            with OPENER.open(req, timeout=65) as resp:
                raw = resp.read(2000001)
                if len(raw) > 2000000: raise ValueError()
                out = json.loads(raw)
            return self.reply(200, out)
        except HTTPError as err:
            return self.reply(err.code if 400 <= err.code <= 599 else 502, {"error":"Provider HTTP error"})
        except (URLError, TimeoutError, ValueError, OSError):
            return self.reply(502, {"error":"Provider transport error"})

if __name__ == "__main__":
    print("Four Seats at http://" + HOST + "/")
    ThreadingHTTPServer(("127.0.0.1",8765), Handler).serve_forever()
