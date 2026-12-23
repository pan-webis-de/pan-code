"""Minimal client of the ChatNoir REST API (https://www.chatnoir.eu/docs/api-general): search and full texts.

Responses are cached on disk, so that an interrupted run continues where it stopped and a repeated run needs no requests.
"""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from pan27_impostors import ImpostorGenerationError

BASE_URL = "https://www.chatnoir.eu"


class _Session(requests.Session):
    """Keeps the API key when ChatNoir redirects /cache to its host for web content; requests would drop it there."""

    def should_strip_auth(self, old_url: str, new_url: str) -> bool:
        new = urlsplit(new_url)
        if new.scheme == "https" and (new.hostname or "").endswith(".chatnoir.eu"):
            return False
        return super().should_strip_auth(old_url, new_url)


class ChatNoirClient:
    def __init__(self, api_key: str, cache_dir: str, timeout: float, max_attempts: int, concurrency: int,
                 base_url: str = BASE_URL):
        self.base_url, self.timeout, self.cache_dir = base_url, timeout, Path(cache_dir).expanduser()
        self.session = _Session()
        # in the header, not in the URL, so that the key never shows up in error messages
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        retry = Retry(total=max_attempts - 1, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=None, raise_on_status=False)
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=concurrency)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def search(self, query: str, index: List[str], size: int, search_method: str) -> List[Dict[str, str]]:
        """The top ``size`` documents for ``query``, as {"index", "uuid"}."""
        body = {"query": query, "index": index, "size": size, "search_method": search_method, "minimal": True}

        def fetch() -> str:
            results = self._request("POST", "/api/v1/_search", json=body).json()["results"]
            return json.dumps([{"index": r["index"], "uuid": r["uuid"]} for r in results])

        return json.loads(self._cached(["search", body], fetch))

    def full_text(self, index: str, uuid: str) -> Optional[str]:
        """The document as plain text (may contain basic HTML formatting), None if ChatNoir does not have it."""
        parameters = {"uuid": uuid, "index": index, "raw": "true", "plain": "true"}

        def fetch() -> str:
            response = self._request("GET", "/cache", params=parameters, missing_ok=True)
            return json.dumps(None if response is None else response.content.decode("utf-8", errors="replace"))

        return json.loads(self._cached(["cache", parameters], fetch))

    def _request(self, method: str, path: str, missing_ok: bool = False, **kwargs) -> Optional[requests.Response]:
        try:
            response = self.session.request(method, self.base_url + path, timeout=self.timeout, **kwargs)
        except requests.RequestException as e:
            raise ImpostorGenerationError(f"ChatNoir is not reachable ({type(e).__name__}: {e}). All responses received "
                                          f"so far are cached: run the same command again to continue.") from e
        if response.status_code == 404 and missing_ok:
            return None
        if response.status_code in (401, 403):
            raise ImpostorGenerationError(f"ChatNoir denied access to {path} (HTTP {response.status_code}): check the "
                                          f"API key in CHATNOIR_KEY.")
        if not response.ok:
            raise ImpostorGenerationError(f"ChatNoir answered {path} with HTTP {response.status_code}: "
                                          f"{response.text[:200]}\nAll responses received so far are cached: run the same "
                                          f"command again to continue.")
        return response

    def _cached(self, key: list, fetch: Callable[[], str]) -> str:
        name = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / name[:2] / f"{name}.json"
        if path.exists():
            return path.read_text(encoding="utf-8")
        value = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
            f.write(value)
        os.replace(f.name, path)  # atomic: an interrupted run leaves no half-written response
        return value
