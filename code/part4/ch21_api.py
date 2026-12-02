"""Listing 21.1 - an API.

Run from code/:  python3 part4/ch21_api.py

An API is a contract, and the contract is more of the work than the
model. This listing puts the serving engine of Chapter 15 behind an
HTTP interface, with the routes a client expects, the error codes a
client can act on, a streaming mode, and a log line for every request.

The server is started on an ephemeral port inside this process, and
the requests below are made over a real socket. Nothing is stubbed.
"""
import json
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402

torch.set_num_threads(1)

MODEL_ID = "raw-model-2026"
PROMPT = b"The Moon Agreement has"
MAX_TOKENS = 24


class Engine:
    """The serving engine, and the log it writes."""

    def __init__(self):
        model, _ = _ref.train_base()
        self.sm = _ref.ServingModel(model)
        self.counter = 0
        self.log = []

    def next_id(self, prefix):
        self.counter += 1
        return "%s-%04d" % (prefix, self.counter)

    def complete(self, prompt, max_tokens, temperature=0.0):
        cache = self.sm.new_cache()
        ids = list(prompt.encode())
        logits = self.sm.forward(torch.tensor([ids], dtype=torch.long), cache)
        out = bytearray()
        for _ in range(max_tokens):
            nxt = int(logits[0, -1].argmax())
            out.append(nxt)
            try:
                logits = self.sm.forward(
                    torch.tensor([[nxt]], dtype=torch.long), cache)
            except ValueError:
                break
        return bytes(out).decode("utf-8", "replace")

    def token(self):
        """The next token, for the streaming route."""
        raise NotImplementedError


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass  # the server writes its own log lines, below

    def _send(self, code, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        engine = self.server.engine
        if self.path == "/healthz":
            status = 200
            self._send(200, {"status": "ok", "model": MODEL_ID})
        elif self.path == "/v1/models":
            status = 200
            self._send(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "owned_by": "Tico Internet LLC"}]})
        else:
            status = 404
            self._send(404, {"error": {"type": "not_found",
                                       "message": "no such route"}})
        engine.log.append({"method": "GET", "path": self.path, "status": status})

    def do_POST(self):
        engine = self.server.engine
        if self.path != "/v1/completions":
            self._send(404, {"error": {"type": "not_found",
                                       "message": "no such route"}})
            engine.log.append({"method": "POST", "path": self.path, "status": 404})
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send(400, {"error": {"type": "invalid_request",
                                       "message": "the body is not JSON"}})
            engine.log.append({"method": "POST", "path": self.path, "status": 400})
            return
        if not isinstance(body, dict) or "prompt" not in body:
            self._send(422, {"error": {"type": "unprocessable",
                                       "message": "prompt is required"}})
            engine.log.append({"method": "POST", "path": self.path, "status": 422})
            return
        prompt = body["prompt"]
        max_tokens = int(body.get("max_tokens", 16))
        request_id = engine.next_id("cmpl")
        started = time.time()
        text = engine.complete(prompt, max_tokens)
        elapsed = time.time() - started
        prompt_tokens = len(prompt.encode())
        completion_tokens = len(text.encode())
        engine.log.append({
            "request_id": request_id, "method": "POST", "path": self.path,
            "status": 200, "model": MODEL_ID, "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms": round(elapsed * 1000, 3),
        })
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for piece in text:
                chunk = {"id": request_id, "object": "text_completion.chunk",
                         "model": MODEL_ID, "choices": [{"text": piece,
                                                        "index": 0}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + bytes([10, 10]))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]" + bytes([10, 10]))
            self.wfile.flush()
            return
        self._send(200, {
            "id": request_id, "object": "text_completion", "model": MODEL_ID,
            "choices": [{"text": text, "index": 0, "finish_reason": "length"}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        })


def request(url, payload=None, method=None, raw=None):
    """A small client, so that the exchanges below are real."""
    if raw is not None:
        data = raw
    elif payload is not None:
        data = json.dumps(payload).encode()
    else:
        data = None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def main():
    torch.manual_seed(0)
    print("THE SERVER")
    print("=" * 68)
    engine = Engine()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.engine = engine
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % port
    print("  listening on the loopback address, on a port the")
    print("  kernel chose")
    print("  (the port is not printed: the kernel picks it at random,")
    print("   and a listing whose output changes from run to run cannot")
    print("   be compared against a recorded one)")
    print("  model                             %s" % MODEL_ID)
    print()

    print("THE ROUTES")
    print("=" * 68)
    status, body = request(base + "/healthz")
    print("  GET  /healthz                     %d  %s" % (status, body))
    status, body = request(base + "/v1/models")
    print("  GET  /v1/models                   %d" % status)
    print("       %s" % body)
    status, body = request(base + "/v1/completions", payload={
        "prompt": PROMPT.decode(), "max_tokens": MAX_TOKENS})
    print("  POST /v1/completions               %d" % status)
    parsed = json.loads(body)
    print("       id            %s" % parsed["id"])
    print("       model         %s" % parsed["model"])
    print("       text          %r" % parsed["choices"][0]["text"])
    print("       usage         %s" % parsed["usage"])
    print()

    print("STREAMING")
    print("=" * 68)
    status, body = request(base + "/v1/completions", payload={
        "prompt": PROMPT.decode(), "max_tokens": 8, "stream": True})
    lines = [l for l in body.split(bytes([10, 10]).decode()) if l.strip()]
    print("  POST with stream true             %d, %d events" % (status, len(lines)))
    for line in lines[:4]:
        chunk = json.loads(line[len("data: "):])
        print("       %r" % chunk["choices"][0]["text"])
    print("       %s" % lines[-1][:96])
    print()
    print("  the last event is the sentinel. A client that does not")
    print("  know the convention waits for the connection to close,")
    print("  and a client that does know it stops a fifth of the way")
    print("  through the response.")
    print()

    print("THE ERRORS")
    print("=" * 68)
    status, body = request(base + "/v1/completions", raw=b"{not json}")
    print("  a body that is not JSON           %d  %s" % (status, body))
    status, body = request(base + "/v1/completions", payload={"max_tokens": 4})
    print("  a body with no prompt             %d  %s" % (status, body))
    status, body = request(base + "/v1/nothing")
    print("  a route that does not exist       %d  %s" % (status, body))
    print()
    print("  three different failures, three different codes: the")
    print("  request was malformed, the request was well formed but")
    print("  incomplete, and the client asked for something that is")
    print("  not there. A client can act on all three, and it can act")
    print("  on all three only if the codes are not all 500.")
    print()

    print("THE LOG")
    print("=" * 68)
    for entry in engine.log:
        shown = dict(entry)
        if "latency_ms" in shown:
            shown["latency_ms"] = "<measured at run time>"
        print("  %s" % json.dumps(shown, indent=2, sort_keys=True))
    print()
    print("  one line per request. The latency field is the one field")
    print("  that changes from run to run, so it is shown here as a")
    print("  placeholder; the server writes the measured value.")
    print()
    print("  the prompt is not in it: the line carries the token")
    print("  counts, which is what a capacity plan needs, and not the")
    print("  text, which is what a privacy policy forbids. Chapter 22")
    print("  is about that trade.")
    print()

    print("WHAT THE API IS NOT")
    print("=" * 68)
    print("  There is no authentication, no rate limit, no timeout, no")
    print("  retry, and no version negotiation. Every one of those is")
    print("  a contract with the client, and every one of them is")
    print("  easier to add later than to retrofit. The listing shows")
    print("  the routes and the codes; the rest is the operator's")
    print("  job.")

    server.shutdown()


if __name__ == "__main__":
    main()
