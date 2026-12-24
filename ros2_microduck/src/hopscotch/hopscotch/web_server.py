"""HTTP side of the control panel: a few JSON endpoints, the page and the
camera as JPEG. Standard library only, and no ROS: web_node.py plugs in a
backend with the methods of ``Backend``.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import socket
import threading
from typing import Protocol
from urllib.parse import urlsplit

MAX_BODY = 1024
VIEWS = ("angled", "topdown")
PAGE_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/panel.css": ("panel.css", "text/css; charset=utf-8"),
    "/panel.js": ("panel.js", "text/javascript; charset=utf-8"),
}


class Backend(Protocol):
    def board(self) -> dict:
        """Everything about the board that does not change."""

    def state(self) -> dict:
        """What is going on now."""

    def jpeg(self, view: str) -> bytes | None:
        """The last image of one of VIEWS."""

    def command(self, request: dict) -> str:
        """Carry out a button; returns what was done. ValueError if invalid."""


def _is_this_machine(host_header: str) -> bool:
    """Was the page asked for by address or by this machine's own name?

    A web page can point its own domain at this address and send orders from
    the visitor's browser (DNS rebinding). Its domain then shows up here.
    """
    name = (urlsplit(f"//{host_header}").hostname or "").lower()
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        own = socket.gethostname().lower()
        return name in ("localhost", own, f"{own}.local")


def _handler(backend: Backend, page_dir: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30  # s, drops idle connections

        def _reply(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            self._reply(status, json.dumps(data, allow_nan=False).encode(), "application/json")

        def _error(self, status: int, message: str) -> None:
            # The body of the request may be unread: do not reuse the connection.
            self.close_connection = True
            self._json(status, {"error": message})

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if not _is_this_machine(self.headers.get("Host", "")):
                self._error(403, "Open the panel by its address")
            elif path in PAGE_FILES:
                name, content_type = PAGE_FILES[path]
                self._reply(200, (page_dir / name).read_bytes(), content_type)
            elif path == "/api/board":
                self._json(200, backend.board())
            elif path == "/api/state":
                self._json(200, backend.state())
            elif path.startswith("/camera/") and path[8:-4] in VIEWS and path.endswith(".jpg"):
                image = backend.jpeg(path[8:-4])
                if image is None:
                    self._error(503, "No image yet")
                else:
                    self._reply(200, image, "image/jpeg")
            else:
                self._error(404, "Not found")

        def do_POST(self) -> None:
            # Another site's page can send a form here, but not JSON, unless
            # this server allows it (CORS), and it does not.
            if not _is_this_machine(self.headers.get("Host", "")):
                self._error(403, "Open the panel by its address")
                return
            if self.headers.get_content_type() != "application/json":
                self._error(415, "Expected application/json")
                return
            if urlsplit(self.path).path != "/api/command":
                self._error(404, "Not found")
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Bad request size")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Expected an object")
                done = backend.command(request)
            except ValueError as error:
                self._error(400, str(error))
            else:
                self._json(200, {"done": done})

        def log_message(self, *_args) -> None:
            pass  # several requests per second

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        pass  # the browser went away half way through a reply


class WebServer:
    """Serves the panel from its own threads until ``close()``."""

    def __init__(self, backend: Backend, page_dir: Path, host: str, port: int):
        self._server = _Server((host, port), _handler(backend, Path(page_dir)))
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
