"""The HTTP side of the control panel, against a fake backend (no ROS)."""

import http.client
import json
from pathlib import Path

import pytest

from hopscotch.web_server import WebServer

PAGE = Path(__file__).resolve().parents[1] / "web"


class FakeBackend:
    def __init__(self):
        self.requests = []

    def board(self):
        return {"squares": []}

    def state(self):
        return {"duck": None}

    def jpeg(self, view):
        return b"\xff\xd8jpeg" if view == "angled" else None

    def command(self, request):
        if request.get("action") != "stop":
            raise ValueError("Unknown action")
        self.requests.append(request)
        return "Stopped"


@pytest.fixture
def panel():
    backend = FakeBackend()
    server = WebServer(backend, PAGE, "127.0.0.1", 0)

    def ask(method, path, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        headers = {name.replace("_", "-"): value for name, value in headers.items()}
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        reply = response.status, response.getheader("Content-Type"), response.read()
        connection.close()
        return reply

    ask.backend = backend
    yield ask
    server.close()


STOP = json.dumps({"action": "stop"})


def test_the_page_and_its_files(panel):
    for path, kind in (("/", "text/html"), ("/panel.css", "text/css"), ("/panel.js", "text/javascript")):
        status, content_type, body = panel("GET", path)
        assert status == 200 and content_type.startswith(kind) and body


def test_board_state_and_camera(panel):
    assert json.loads(panel("GET", "/api/board")[2]) == {"squares": []}
    assert json.loads(panel("GET", "/api/state")[2]) == {"duck": None}
    assert panel("GET", "/camera/angled.jpg")[:2] == (200, "image/jpeg")
    assert panel("GET", "/camera/topdown.jpg")[0] == 503  # no image yet


@pytest.mark.parametrize("path", ["/nothing", "/../setup.py", "/camera/other.jpg", "/camera/angled"])
def test_nothing_else_is_served(panel, path):
    assert panel("GET", path)[0] == 404


def test_a_command(panel):
    status, _, body = panel("POST", "/api/command", STOP, Content_Type="application/json")
    assert status == 200 and json.loads(body) == {"done": "Stopped"}
    assert panel.backend.requests == [{"action": "stop"}]


@pytest.mark.parametrize("body", ["", "{", "[1]", '{"action": "fly"}', " " * 5000])
def test_bad_commands_are_refused(panel, body):
    assert panel("POST", "/api/command", body, Content_Type="application/json")[0] == 400
    assert not panel.backend.requests


def test_other_web_pages_cannot_give_orders(panel):
    # What a form or a "simple" request of another site can send.
    assert panel("POST", "/api/command", STOP, Content_Type="text/plain")[0] == 415
    # A site whose domain was pointed at this address.
    rebound = {"Host": "evil.example:8080", "Content_Type": "application/json"}
    assert panel("POST", "/api/command", STOP, **rebound)[0] == 403
    assert panel("GET", "/api/state", Host="evil.example")[0] == 403
    assert not panel.backend.requests
