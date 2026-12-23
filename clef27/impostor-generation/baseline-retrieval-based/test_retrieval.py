"""Tests against a local stand-in for ChatNoir (run: pytest)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

import chatnoir_client
from chatnoir_client import ChatNoirClient, _Session
from pan27_impostors import ImpostorGenerationError
from retrieval_based_impostor_generator import RetrievalBasedImpostorGenerator

TEXT = " ".join(f"{word} {word}" for word in "castle river garden winter letter soldier morning silence".split()) + " the end"


class ChatNoir:
    """Every query finds ``size`` documents, half of them shared by all queries. ``status`` maps uuid -> HTTP statuses."""

    def __init__(self):
        self.requests, self.status, self.lock = [], {}, threading.Lock()
        self.document = lambda uuid: f"<p>{uuid} &amp; " + f"word{uuid} castle " * 20 + "</p>"
        chatnoir = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self, status, body):
                self.send_response(status)
                self.send_header("Content-Length", str(len(body.encode())))
                self.end_headers()
                self.wfile.write(body.encode())

            def record(self, request):
                with chatnoir.lock:
                    chatnoir.requests.append((urlsplit(self.path).path, request, self.headers["Authorization"], self.path))
                    if self.headers["Authorization"] != "Bearer s3cret":
                        return 401
                    statuses = chatnoir.status.get(request.get("uuid"), [])
                    return statuses.pop(0) if statuses else 200

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, size = self.record(request), request["size"]
                own = request["query"].replace(" ", "-")
                uuids = [f"shared{i}" if i % 2 else f"{own}{i}" for i in range(size)]
                self.answer(status, json.dumps({"results": [{"index": request["index"][0], "uuid": u} for u in uuids]}))

            def do_GET(self):
                request = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
                self.answer(self.record(request), chatnoir.document(request["uuid"]))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def chatnoir(monkeypatch):
    server = ChatNoir()
    monkeypatch.setenv("CHATNOIR_KEY", "s3cret")
    monkeypatch.setattr(ChatNoirClient.__init__, "__defaults__", (server.url,))
    yield server
    server.server.shutdown()


@pytest.fixture
def make(tmp_path):
    return lambda **kwargs: RetrievalBasedImpostorGenerator(
        **{"n_queries": 5, "results_per_query": 10, "min_words": 10, "cache_dir": str(tmp_path), **kwargs})


def test_impostors_are_retrieved_documents_cut_to_the_length_of_the_text(chatnoir, make):
    impostors = make()(TEXT, 5)
    assert len(set(impostors)) == 5
    assert all(len(i.split()) == len(TEXT.split()) and "<p>" not in i and " & " in i for i in impostors)
    searches = [request for path, request, _, _ in chatnoir.requests if path == "/api/v1/_search"]
    assert len(searches) == 5
    assert all(r["index"] == ["msmarco-document"] and r["size"] == 10 and r["search_method"] == "bm25" for r in searches)
    assert all(3 <= len(r["query"].split()) <= 5 for r in searches)
    uuids = [request["uuid"] for path, request, _, _ in chatnoir.requests if path == "/cache"]
    assert len(uuids) == len(set(uuids)) == 5 * 5 + 5  # every document is requested once


def test_the_key_comes_from_the_environment_and_stays_out_of_urls_and_logs(chatnoir, make, monkeypatch):
    monkeypatch.setenv("CHATNOIR_KEY", "s3cret\n")
    generator = make()
    generator(TEXT, 5)
    assert all(key == "Bearer s3cret" and "s3cret" not in url for _, _, key, url in chatnoir.requests)
    assert "s3cret" not in json.dumps(generator.describe())
    monkeypatch.delenv("CHATNOIR_KEY")
    with pytest.raises(ImpostorGenerationError, match="CHATNOIR_KEY"):
        make()
    with pytest.raises(ImpostorGenerationError, match="HTTP 401.*CHATNOIR_KEY"):
        make(api_key="wrong", seed=1)(TEXT, 5)


def test_a_repeated_run_is_identical_and_needs_no_requests(chatnoir, make):
    first = make()(TEXT, 5)
    chatnoir.requests.clear()
    assert make()(TEXT, 5) == first and not chatnoir.requests


def test_errors_are_retried_missing_documents_skipped_and_failed_runs_continue(chatnoir, make):
    chatnoir.status = {"shared3": [404], "shared5": [500, 500]}
    with pytest.raises(ImpostorGenerationError, match="(?s)HTTP 500.*run the same command again"):
        make(max_attempts=2, concurrency=1)(TEXT, 5)
    chatnoir.requests.clear()
    chatnoir.status = {"shared7": [503]}
    assert len(make(max_attempts=3)(TEXT, 5)) == 5
    requested = [request["uuid"] for path, request, _, _ in chatnoir.requests if path == "/cache"]
    assert requested.count("shared7") == 2 and "shared1" not in requested and "shared3" not in requested


def test_short_documents_and_duplicates_do_not_count(chatnoir, make):
    with pytest.raises(ImpostorGenerationError, match="Retrieved 0 documents with at least 300 words"):
        make(min_words=300)(TEXT, 5)
    chatnoir.document = lambda uuid: "the same text " * 10
    with pytest.raises(ImpostorGenerationError, match="Retrieved 1 documents"):
        make(seed=2, index="other")(TEXT, 5)


def test_the_key_only_follows_redirects_within_chatnoir():
    strip = _Session().should_strip_auth
    cache = chatnoir_client.BASE_URL + "/cache"
    assert not strip(cache, "https://chatnoir-webcontent.chatnoir.eu/?uuid=x")
    for other in ("https://example.org/", "https://evilchatnoir.eu/", "http://chatnoir-webcontent.chatnoir.eu/"):
        assert strip(cache, other)
