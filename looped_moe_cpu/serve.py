"""Private text chat server. No external calls, prompt logging or tool execution."""

import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .model import LIMIT, MAX_NEW, MODEL, ROOT, Chat

# libgomp keeps one thread team per calling thread. Keep warmup and every
# decode on the same host thread so there is exactly one four-thread team.
inference = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
engine = None
busy = threading.Lock()
active = {}
files = {
    "/": ("index.html", "text/html"),
    "/ui.css": ("ui.css", "text/css"),
    "/ui.js": ("ui.js", "text/javascript"),
    "/logo.svg": ("logo.svg", "image/svg+xml"),
}


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


class Handler(BaseHTTPRequestHandler):
    server_version = "LoopedMoE"
    sys_version = ""

    def log_message(self, *args):
        pass

    def headers_for(self, code, mime, length=None):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; base-uri 'none'; object-src 'none'; form-action 'none'",
        )
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def reply(self, obj, code=200):
        data = encode(obj)
        self.headers_for(code, "application/json", len(data))
        self.wfile.write(data)

    def error(self, msg, code=400):
        self.reply({"error": {"message": msg}}, code)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in files:
            file, mime = files[path]
            data = (ROOT / "web" / file).read_bytes()
            self.headers_for(200, mime, len(data))
            self.wfile.write(data)
        elif path == "/health":
            self.reply(
                {
                    "status": "ok",
                    "model": MODEL,
                    "context": LIMIT,
                    "max_tokens": MAX_NEW,
                    "busy": busy.locked(),
                }
            )
        elif path == "/v1/models":
            self.reply(
                {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "Fermion Research"}]}
            )
        else:
            self.error("Not found", 404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/v1/chat/completions", "/stop"):
            return self.error("Not found", 404)
        if self.headers.get_content_type() != "application/json":
            return self.error("Set the Content-Type header to application/json.", 415)
        try:
            self.connection.settimeout(30)
            n = int(self.headers.get("Content-Length", "0"))
            if n < 1 or n > 131072:
                return self.error("The request body must be between 1 and 131,072 bytes.", 413)
            req = json.loads(self.rfile.read(n))
            if not isinstance(req, dict):
                raise ValueError
            rid = req.get("request_id", uuid.uuid4().hex)
            if not isinstance(rid, str) or not re.fullmatch("[A-Za-z0-9-]{12,64}", rid):
                raise ValueError
            length = req.get("max_tokens", MAX_NEW)
            if type(length) is not int or not 1 <= length <= MAX_NEW:
                return self.error(f"Set max_tokens to an integer between 1 and {MAX_NEW}.")
            if req.get("model", MODEL) != MODEL:
                return self.error("Set the model to neutrino-2.")
        except (ValueError, TypeError, RecursionError):
            return self.error("Invalid request. Check the JSON body and request ID.")
        if path == "/stop":
            event = active.get(rid)
            if event:
                event.set()
            return self.reply({"stopped": bool(event)})
        if not busy.acquire(timeout=2):
            return self.error("Another reply is in progress. Please try again shortly.", 429)
        event = active[rid] = threading.Event()
        try:
            inference.submit(self.generate, req, rid, length, event).result()
        finally:
            active.pop(rid, None)
            busy.release()

    def generate(self, req, rid, length, event):
        streaming = req.get("stream") is True
        started = False
        try:
            try:
                prompt = engine.encode(req.get("messages"))
            except ValueError as e:
                return self.error(str(e))
            base = {"id": "chatcmpl-" + rid, "created": int(time.time()), "model": MODEL}

            def chunk(delta, reason=None, **extra):
                msg = dict(
                    base,
                    object="chat.completion.chunk",
                    choices=[{"index": 0, "delta": delta, "finish_reason": reason}],
                    **extra,
                )
                self.wfile.write(b"data: " + encode(msg) + b"\n\n")
                self.wfile.flush()

            if streaming:
                self.headers_for(200, "text/event-stream")
                started = True
                chunk({"role": "assistant"})
            result = []
            for text in engine.stream(prompt, length, event):
                if event.is_set():
                    return
                if text is None:
                    if streaming:
                        self.wfile.write(b": reading\n\n")
                    continue
                result.append(text)
                if streaming:
                    chunk({"content": text})
            if event.is_set():
                return
            usage = {
                "prompt_tokens": len(prompt),
                "completion_tokens": engine.count,
                "total_tokens": len(prompt) + engine.count,
            }
            timing = {"seconds": round(engine.seconds, 2), "first_token": round(engine.first or 0, 2)}
            if engine.rate is not None:
                timing["tokens_per_second"] = round(engine.rate, 2)
            if streaming:
                chunk({}, engine.finish, usage=usage, timing=timing)
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.reply(
                    dict(
                        base,
                        object="chat.completion",
                        usage=usage,
                        timing=timing,
                        choices=[
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(result)},
                                "finish_reason": engine.finish,
                            }
                        ],
                    )
                )
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception:
            engine.cache.clear()
            if started:
                self.wfile.write(b'data: {"error":{"message":"Could not generate a reply. Please try again."}}\n\n')
            else:
                self.error("Could not generate a reply. Please try again.", 500)


def serve(library, models, port):
    global engine
    with ThreadingHTTPServer(("127.0.0.1", port), Handler, bind_and_activate=False) as server:
        server.server_bind()
        engine = inference.submit(Chat, library, models).result()
        server.server_activate()
        print(f"Chat ready at http://127.0.0.1:{port}/", flush=True)
        print("Powered by Neutrino, Fermion Research", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopping local server.", flush=True)
        finally:
            for event in list(active.values()):
                event.set()
            inference.shutdown(wait=True)
