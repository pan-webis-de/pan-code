"""Tests against a local stand-in for the endpoint (run: pytest)."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pan27_impostors import ImpostorGenerationError
from hugging_face_endpoint_impostor_generator import HuggingFaceEndpointImpostorGenerator
from openai_impostor_generator import OpenAIImpostorGenerator


class Endpoint:
    """Answers every request with ``reply(request, number)``: a text, None, an HTTP status, or a delay in seconds (float)."""

    def __init__(self):
        self.requests, self.headers, self.lock = [], [], threading.Lock()
        self.reply = lambda request, number: f"sample {request['seed']}"
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with endpoint.lock:
                    endpoint.requests.append(request)
                    endpoint.headers.append(dict(self.headers))
                    number = len(endpoint.requests)
                reply, status = endpoint.reply(request, number), 200
                if isinstance(reply, float):
                    time.sleep(reply)
                    reply = "late"
                elif isinstance(reply, int):
                    status = reply
                body = json.dumps({"choices": [{"message": {"content": reply}}]} if status == 200
                                  else {"error": {"message": "broken"}}).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:  # the client gave up
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def endpoint():
    e = Endpoint()
    yield e
    e.server.shutdown()


@pytest.fixture
def make(endpoint, tmp_path):
    return lambda **kwargs: HuggingFaceEndpointImpostorGenerator(
        **{"model": "org/any-model", "base_url": endpoint.url, "cache_dir": str(tmp_path), **kwargs})


def test_samples_stay_distinct_and_identical_when_read_from_the_cache(endpoint, make):
    first = make()("a text", 25)
    assert len(set(first)) == 25
    again = make()
    assert again("a text", 25) == first and len(endpoint.requests) == 25
    assert again.describe()["cache_hits"] == 25
    assert not set(make(seed=43)("a text", 25)) & set(first)


def test_model_and_request_are_settings(endpoint, make):
    make(model="other/model", api_key="k", extra_body={"top_k": 5}, max_tokens=7)("a text", 1)
    request = endpoint.requests[0]
    assert (request["model"], request["top_k"], request["max_tokens"]) == ("other/model", 5, 7)
    assert endpoint.headers[0]["Authorization"] == "Bearer k"


def test_timeouts_and_server_errors_are_retried(endpoint, make):
    endpoint.reply = lambda request, number: {1: 3.0, 2: 503}.get(number, f"sample {number}")
    assert len(make(timeout=1)("a text", 3)) == 3
    assert len(endpoint.requests) == 5


def test_a_failed_run_continues_from_the_cache(endpoint, make):
    bad = 42 * 100_000 + 1
    endpoint.reply = lambda request, number: 500 if request["seed"] == bad else "fine"
    with pytest.raises(ImpostorGenerationError, match="(?s)1 of 3 requests .*run the same command again"):
        make(max_attempts=2)("a text", 3)
    endpoint.requests.clear()
    endpoint.reply = lambda request, number: "now fine"
    assert sorted(make()("a text", 3)) == ["fine", "fine", "now fine"]
    assert [r["seed"] for r in endpoint.requests] == [bad]


def test_empty_answers_are_replaced_and_reasoning_is_removed(endpoint, make):
    replies = {1: None, 2: "  ", 3: "<think>cut off", 4: "<think>hm</think>\nA", 5: "hm</think> B"}
    endpoint.reply = lambda request, number: replies.get(number, "C")
    assert sorted(make(concurrency=1)("a text", 5)) == ["A", "B", "C", "C", "C"]

    endpoint.reply = lambda request, number: None
    with pytest.raises(ImpostorGenerationError, match="only 0 of 2 non-empty"):
        make()("another text", 2)


def test_an_endpoint_that_does_not_sample_is_an_error(endpoint, make):
    endpoint.reply = lambda request, number: "always the same"
    with pytest.raises(ImpostorGenerationError, match="does not sample"):
        make()("a text", 3)


def test_openai(endpoint, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ImpostorGenerationError, match="OPENAI_API_KEY"):
        OpenAIImpostorGenerator(cache_dir=str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "s3cret")
    monkeypatch.setattr(OpenAIImpostorGenerator, "BASE_URL", endpoint.url)
    generator = OpenAIImpostorGenerator(cache_dir=str(tmp_path), rpm=0)
    assert len(set(generator("a text", 3))) == 3
    assert endpoint.headers[0]["Authorization"] == "Bearer s3cret"
    # reasoning models reject top_p and max_tokens
    assert set(endpoint.requests[0]) == {"model", "messages", "temperature", "seed"}
    assert "s3cret" not in json.dumps(generator.describe())
