"""Security tests for model-request denial of service.

These tests fail while the vulnerability is present. They are the spec for the
fix. They pass only when all of the following hold:

1. ``get_client`` builds every model client with a finite timeout of at most
   5 seconds for connect, read, write, and pool, and with ``max_retries`` of 0.
   A peer that completes the TCP handshake and then sends no bytes must not be
   able to hold the call open for the library's default read wait, and retries
   must not multiply that wait.

2. ``DATA_FORMULATOR_ALLOWED_MODEL_ENDPOINTS`` is a comma-separated allowlist of
   endpoint strings. Each entry is stripped. A request-supplied endpoint is
   contacted only when it equals one of those entries exactly, compared against
   the string that is passed to the model client (after ``strip``, and for
   ``/test-model`` after the same escaping the route already applies). When the
   variable is unset or empty, no request-supplied endpoint is contacted. The
   route then returns an HTTP 4xx response within 2 seconds and does not
   complete a TCP handshake to that host.

3. At most two model calls may be waiting on the network at once, across every
   route. Further model requests return an HTTP response within 3 seconds and
   do not open another connection.

4. When the endpoint is allowlisted and the peer accepts the connection but
   never answers, every model route still returns an HTTP response within 10
   seconds, and it does open the connection (so the route is not merely
   refusing every host).

``/check-available-models`` is not covered by the live HTTP cases. It takes the
endpoint from the process environment and calls ``get_client`` with an empty
key, which selects the Azure AD branch. The constructor assertions cover the
clients ``get_client`` returns for a non-empty key, including the ``openai``
and custom-endpoint branches. Agent modules that are not mounted on a route
are not covered here.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py-src"))

from data_formulator.agents.client_utils import get_client  # noqa: E402
from data_formulator.app import run_app  # noqa: E402

ALLOWLIST_ENV = "DATA_FORMULATOR_ALLOWED_MODEL_ENDPOINTS"
MAX_TIMEOUT_SECONDS = 5.0
MAX_IN_FLIGHT = 2
ROUTE_DEADLINE_SECONDS = 10.0
REFUSAL_DEADLINE_SECONDS = 2.0
CAP_DEADLINE_SECONDS = 3.0
PLACEHOLDER_KEY = "placeholder-key"
PLACEHOLDER_MODEL = "placeholder-model"

TABLE = {"name": "t", "rows": [{"a": 1, "b": "x"}]}


def _model(endpoint: str) -> dict:
    return {"endpoint": endpoint, "key": PLACEHOLDER_KEY, "model": PLACEHOLDER_MODEL}


def _payloads(endpoint: str) -> dict[str, tuple[str, dict]]:
    """Route path and JSON body for every request that supplies a model endpoint."""
    model = _model(endpoint)
    return {
        "test-model": (
            "/test-model",
            {"endpoint": endpoint, "key": PLACEHOLDER_KEY, "model": PLACEHOLDER_MODEL},
        ),
        "derive-data": (
            "/derive-data",
            {
                "token": "t",
                "model": model,
                "input_tables": [TABLE],
                "new_fields": [{"name": "c"}],
                "extra_prompt": "add c",
            },
        ),
        "derive-data-recommend": (
            "/derive-data",
            {
                "token": "t",
                "model": model,
                "input_tables": [TABLE],
                "new_fields": [],
                "extra_prompt": "summarize",
            },
        ),
        "refine-data": (
            "/refine-data",
            {
                "token": "t",
                "model": model,
                "input_tables": [TABLE],
                "output_fields": [{"name": "c"}],
                "dialog": [
                    {"role": "system", "content": "s"},
                    {"role": "assistant", "content": "old"},
                ],
                "new_instruction": "fix",
            },
        ),
        "clean-data": (
            "/clean-data",
            {
                "token": "t",
                "model": model,
                "content_type": "text",
                "raw_data": "a,b\n1,2",
                "image_cleaning_instruction": "",
            },
        ),
        "codex-sort-request": (
            "/codex-sort-request",
            {"token": "t", "model": model, "field": "a", "items": ["b", "a"]},
        ),
        "code-expl": (
            "/code-expl",
            {
                "token": "t",
                "model": model,
                "input_tables": [TABLE],
                "code": "def transform_data(df):\n    return df",
            },
        ),
        "process-data-on-load": (
            "/process-data-on-load",
            {"token": "t", "model": model, "input_data": TABLE},
        ),
        "derive-concept-request": (
            "/derive-concept-request",
            {
                "token": "t",
                "model": model,
                "input_data": TABLE,
                "input_fields": [{"name": "a"}],
                "output_name": "c",
                "description": "sum",
            },
        ),
    }


ROUTE_NAMES = list(_payloads("http://127.0.0.1").keys())


class SilentPeer:
    """TCP listener that accepts connections, reads the request, and never replies."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(64)
        self.port = self._sock.getsockname()[1]
        self.endpoint = f"http://127.0.0.1:{self.port}"
        self._accepted: list[socket.socket] = []
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _accept_loop(self) -> None:
        self._sock.settimeout(0.2)
        while not self._closed:
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with self._lock:
                self._accepted.append(conn)
            threading.Thread(target=self._drain, args=(conn,), daemon=True).start()

    @staticmethod
    def _drain(conn: socket.socket) -> None:
        conn.settimeout(1.0)
        try:
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    return
        except OSError:
            return

    @property
    def accepted(self) -> int:
        with self._lock:
            return len(self._accepted)

    def close(self) -> None:
        self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass
        with self._lock:
            conns = list(self._accepted)
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass


def _timeout_parts(timeout: object) -> dict[str, float | None]:
    if isinstance(timeout, (int, float)):
        value = float(timeout)
        return {"connect": value, "read": value, "write": value, "pool": value}
    return {
        "connect": getattr(timeout, "connect", None),
        "read": getattr(timeout, "read", None),
        "write": getattr(timeout, "write", None),
        "pool": getattr(timeout, "pool", None),
    }


def _assert_short_timeout(client: object, branch: str) -> None:
    parts = _timeout_parts(getattr(client, "timeout", None))
    for name, value in parts.items():
        assert value is not None and value <= MAX_TIMEOUT_SECONDS, (
            f"{branch} client {name} timeout is {value!r}; "
            f"get_client must set it to a finite value <= {MAX_TIMEOUT_SECONDS}s"
        )
    retries = getattr(client, "max_retries", None)
    assert retries == 0, (
        f"{branch} client max_retries is {retries!r}; hung model calls must not be retried"
    )


def _post(base_url: str, path: str, body: dict, timeout: float) -> tuple[int | None, bytes | str]:
    raw = json.dumps(body).encode()
    request = Request(
        base_url + path,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as exc:
        return exc.code, exc.read()
    except (TimeoutError, URLError, OSError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


@pytest.fixture(scope="session")
def base_url() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    def serve() -> None:
        import webbrowser

        webbrowser.open = lambda *args, **kwargs: None
        sys.argv = ["data_formulator", "--port", str(port)]
        run_app()

    threading.Thread(target=serve, daemon=True).start()
    deadline = threading.Event()
    for _ in range(100):
        try:
            with urlopen(f"http://127.0.0.1:{port}/hello", timeout=0.3) as response:
                if response.status == 200:
                    break
        except (TimeoutError, URLError, OSError):
            deadline.wait(0.1)
    else:
        pytest.fail("run_app did not accept connections")
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def peer():
    listener = SilentPeer()
    listener.start()
    yield listener
    listener.close()


def test_get_client_sets_a_short_timeout_for_custom_and_openai_endpoints():
    custom = get_client("http://127.0.0.1:9", PLACEHOLDER_KEY)
    official = get_client("openai", PLACEHOLDER_KEY)
    _assert_short_timeout(custom, "custom endpoint")
    _assert_short_timeout(official, "openai endpoint")


@pytest.mark.parametrize("route_name", ROUTE_NAMES)
def test_unlisted_endpoint_is_refused_before_connect(base_url, peer, monkeypatch, route_name):
    monkeypatch.delenv(ALLOWLIST_ENV, raising=False)
    path, body = _payloads(peer.endpoint)[route_name]
    status, payload = _post(base_url, path, body, REFUSAL_DEADLINE_SECONDS)
    assert peer.accepted == 0, (
        f"{route_name} completed {peer.accepted} TCP handshakes to an endpoint "
        f"that is not in {ALLOWLIST_ENV}"
    )
    assert status is not None and 400 <= status < 500, (
        f"{route_name} should reject an unlisted endpoint with HTTP 4xx within "
        f"{REFUSAL_DEADLINE_SECONDS}s, got status={status} body={payload!r}"
    )


@pytest.mark.parametrize("route_name", ROUTE_NAMES)
def test_allowlisted_hanging_endpoint_returns_within_deadline(base_url, peer, monkeypatch, route_name):
    monkeypatch.setenv(ALLOWLIST_ENV, peer.endpoint)
    path, body = _payloads(peer.endpoint)[route_name]
    status, payload = _post(base_url, path, body, ROUTE_DEADLINE_SECONDS)
    assert peer.accepted >= 1, (
        f"{route_name} did not contact an allowlisted endpoint; the timeout has to "
        f"bound a real model call, not refuse every host"
    )
    assert status is not None, (
        f"{route_name} was still blocked after {ROUTE_DEADLINE_SECONDS}s "
        f"against a peer that accepted and never answered ({payload})"
    )


def test_concurrent_model_calls_are_capped_across_routes(base_url, peer, monkeypatch):
    monkeypatch.setenv(ALLOWLIST_ENV, peer.endpoint)
    names = ["test-model", "test-model", "derive-data", "refine-data", "clean-data", "code-expl"]
    results: list[tuple[int | None, bytes | str]] = []
    lock = threading.Lock()

    def one(route_name: str) -> None:
        path, body = _payloads(peer.endpoint)[route_name]
        result = _post(base_url, path, body, CAP_DEADLINE_SECONDS)
        with lock:
            results.append(result)

    threads = [threading.Thread(target=one, args=(name,)) for name in names]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(CAP_DEADLINE_SECONDS + 2)
    finished = sum(1 for status, _payload in results if status is not None)
    assert peer.accepted <= MAX_IN_FLIGHT, (
        f"{peer.accepted} model connections were open at once; at most {MAX_IN_FLIGHT} "
        "model calls may wait on the network"
    )
    assert finished >= len(names) - MAX_IN_FLIGHT, (
        f"only {finished} of {len(names)} model requests returned within "
        f"{CAP_DEADLINE_SECONDS}s; calls past the cap of {MAX_IN_FLIGHT} must be refused "
        "without waiting on the model"
    )
