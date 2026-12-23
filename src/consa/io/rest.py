"""A read-only HTTP/JSON view of a running mind (after CST's io.rest RESTServer).

    server = serve(mind, port=8642)      # background thread
    # GET /           -> summary: stages, codelets, memories, cycles
    # GET /memories   -> every memory object's content (as text when not JSON)
    # GET /trace      -> the codelet trace
    # GET /workspace  -> global workspace broadcasts
    server.shutdown()

Binds to 127.0.0.1 by default. It only reads; it never changes the mind.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _safe(v):
    try:
        json.dumps(v)
        return v
    except (TypeError, ValueError):
        return repr(v)[:500]


def snapshot(mind) -> dict:
    return dict(stages=list(mind.stages), cycles=mind.cycles,
                codelets=[dict(name=c.name, stage=s, threshold=float(c.threshold), activation=float(c.activation),
                               reads=list(getattr(c, "reads", ())), writes=list(getattr(c, "writes", ())))
                          for s, c in mind.codelets],
                memories=sorted(mind.memories))


def serve(mind, port: int = 8642, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            routes = {
                "/": lambda: snapshot(mind),
                "/memories": lambda: {n: _safe(mind.read(n)) for n in sorted(mind.memories)},
                "/trace": lambda: [dict(stage=s, codelet=c, activation=a, ran=r) for s, c, a, r in mind.trace],
                "/workspace": lambda: _safe(mind.workspace()),
            }
            fn = routes.get(self.path.rstrip("/") or "/")
            if fn is None:
                self.send_error(404)
                return
            body = json.dumps(fn(), default=repr).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
