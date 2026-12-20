import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import requests
from requests.hedging import HedgedAdapter


class Server:
    """Answers after delays taken from a list, one per request in order."""

    def __init__(self, delays):
        self.delays = list(delays)
        self.requests = []
        lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                with lock:
                    index = len(server.requests)
                    server.requests.append((self.command, self.path))
                delay = server.delays[index] if index < len(server.delays) else 0
                if isinstance(delay, tuple):  # Drop the connection after a while
                    time.sleep(delay[1])
                    delay = None
                if delay is None:  # Drop the connection
                    self.close_connection = True
                    self.connection.shutdown(2)
                    return
                time.sleep(delay)
                body = str(index).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_POST = do_GET

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def session():
    s = requests.Session()
    yield s
    s.close()


def mount(session, **kwargs):
    adapter = HedgedAdapter(**kwargs)
    session.mount("http://", adapter)
    return adapter


def test_slow_request_is_hedged(session):
    server = Server([1.0, 0])
    mount(session, delay=0.1)
    start = time.monotonic()
    response = session.get(server.url)
    assert time.monotonic() - start < 0.8
    assert response.text == "1"
    assert 0.1 <= response.elapsed.total_seconds() < 0.8
    assert len(server.requests) == 2
    server.close()


def test_fast_request_is_not_hedged(session):
    server = Server([0])
    mount(session, delay=0.5)
    assert session.get(server.url).text == "0"
    assert len(server.requests) == 1
    server.close()


def test_first_response_wins_when_both_arrive(session):
    server = Server([0.3, 0.6])
    mount(session, delay=0.1)
    assert session.get(server.url).text == "0"
    server.close()


def test_post_is_never_hedged(session):
    server = Server([0.5])
    mount(session, delay=0)
    assert session.post(server.url, data=b"x").text == "0"
    assert len(server.requests) == 1
    server.close()


def test_streamed_body_is_never_hedged(session):
    server = Server([0.3])
    mount(session, delay=0, methods=frozenset({"POST"}))
    session.post(server.url, data=iter([b"a"]))
    assert len(server.requests) == 1
    session.post(server.url, data=b"a")
    assert len(server.requests) == 3
    server.close()


def test_error_of_one_copy_is_ignored(session):
    server = Server([("drop", 0.1), 0.3])
    mount(session, delay=0.05, max_retries=0)
    assert session.get(server.url).text == "1"
    server.close()


def test_both_copies_fail(session):
    server = Server([None, None])
    mount(session, delay=0.05, max_retries=0)
    with pytest.raises(requests.ConnectionError):
        session.get(server.url)
    server.close()


def test_automatic_delay(session):
    server = Server([0.01] * 30 + [1.0])
    adapter = mount(session)
    for _ in range(20):
        assert adapter.current_delay() is None
        session.get(server.url)
    assert 0.005 < adapter.current_delay() < 0.5
    for _ in range(10):
        session.get(server.url)
    start = time.monotonic()
    assert session.get(server.url).text == "31"
    assert time.monotonic() - start < 0.8
    server.close()


def test_invalid_arguments():
    with pytest.raises(ValueError):
        HedgedAdapter(delay=-1)
    with pytest.raises(ValueError):
        HedgedAdapter(quantile=1)


def test_pickle(session):
    import pickle

    server = Server([1.0, 0])
    mount(session, delay=0.1, quantile=0.9)
    copy = pickle.loads(pickle.dumps(session))
    adapter = copy.get_adapter(server.url)
    assert (adapter.delay, adapter.quantile) == (0.1, 0.9)
    assert copy.get(server.url).text == "1"
    copy.close()
    server.close()
