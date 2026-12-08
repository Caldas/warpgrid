"""A small OpenAI-compatible streaming server used to test the benchmark runner."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CODE_REPLY = "Here it is:\n```cpp\nint main() { return 0; }\n```\n"
BROKEN_CODE_REPLY = "```cpp\nint main( { return 0 }\n```\n"
PROSE_REPLY = "Memory bandwidth bounds decode because every token reads all active weights once. " * 4


class _Server(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True


class FakeServer:
    """Serves ``/v1/models`` and streaming ``/v1/chat/completions`` on a random local port."""

    def __init__(self, token_delay: float = 0.001, first_token_delay: float = 0.005, broken_code: bool = False,
                 omit_done: bool = False, omit_usage: bool = False, error_event: bool = False, trickle_s: float = 0.0, trickle_headers: bool = False,
                 chunked: bool = False, version: str | None = "v0.8.0"):
        self.token_delay = token_delay
        self.first_token_delay = first_token_delay
        self.broken_code = broken_code
        self.omit_done = omit_done
        self.omit_usage = omit_usage
        self.error_event = error_event
        self.trickle_s = trickle_s
        self.trickle_headers = trickle_headers
        self.chunked = chunked
        self.version = version
        self.requests: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        self._httpd = _Server(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        """Base URL of the server."""
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "FakeServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def reply_for(self, user_text: str) -> str:
        """Return the canned reply for a user prompt."""
        if "C++" in user_text or "code" in user_text.lower():
            return BROKEN_CODE_REPLY if self.broken_code else CODE_REPLY
        return PROSE_REPLY

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    health = {"status": "ok"}
                    if server.version is not None:
                        health["version"] = server.version
                    body = json.dumps(health).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path != "/v1/models":
                    self.send_error(404)
                    return
                body = json.dumps({"data": [{"id": "fake-model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                with server._lock:
                    server.requests.append(payload)
                    server.in_flight += 1
                    server.max_in_flight = max(server.max_in_flight, server.in_flight)
                try:
                    self._stream(payload)
                finally:
                    with server._lock:
                        server.in_flight -= 1

            def _stream(self, payload):
                user = next(m["content"] for m in payload["messages"] if m["role"] == "user")
                words = server.reply_for(user).split(" ")
                tokens = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
                tokens = tokens[: payload.get("max_tokens", len(tokens))]
                if server.trickle_headers:
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
                    stop = time.perf_counter() + server.trickle_s
                    while time.perf_counter() < stop:
                        try:
                            self.wfile.write(b"a")
                            self.wfile.flush()
                        except OSError:
                            return
                        time.sleep(0.05)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if server.chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                time.sleep(server.first_token_delay)
                if server.error_event:
                    self.wfile.write(b'data: {"error": "out of KV blocks"}\n\n')
                    self.wfile.flush()
                    return
                if server.trickle_s and not server.trickle_headers:
                    stop = time.perf_counter() + server.trickle_s
                    self.wfile.write(b'data: {"choices": ')
                    while time.perf_counter() < stop:
                        try:
                            self.wfile.write(b" ")
                            self.wfile.flush()
                        except OSError:
                            return
                        time.sleep(0.05)
                    return
                for token in tokens:
                    chunk = {"choices": [{"delta": {"content": token}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(server.token_delay)
                prompt_tokens = sum(len(m["content"].split()) for m in payload["messages"])
                usage = {"prompt_tokens": prompt_tokens, "completion_tokens": len(tokens)}
                if not server.omit_usage:
                    final = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}
                    self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                if not server.omit_done:
                    self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        return Handler
