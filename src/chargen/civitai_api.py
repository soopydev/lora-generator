"""The only code that talks to Civitai (design 2026-12-14).

These are the calls Civitai's own website makes, not its documented API: read from its public source on 2026-12-14
(github.com/civitai/civitai), whose MCP server calls them with a personal API key the same way. They can change without
notice. Nothing here publishes anything."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import httpx

HOSTS = ("civitai.com", "civitai.red")
TRIES = 3  # per part
BLOCK = 1 << 20


class CivitaiError(RuntimeError):
    """What went wrong, for the user. Never holds the key or an upload URL (those are signed)."""


class Cancelled(CivitaiError):
    pass


class Unanswered(CivitaiError):
    """No usable answer: the request may have done its work all the same."""


def devalue(text: str):
    """Decode a devalue string: a JSON list in which objects and lists hold positions in that list. Civitai is moving
    its answers to it. What only JavaScript has (undefined, NaN, ...) is None, a Date its text."""
    flat = json.loads(text)
    if not isinstance(flat, list):  # a single negative number: undefined, NaN, ...
        return None

    def at(i):
        if not isinstance(i, int) or i < 0:
            return None
        v = flat[i]
        if isinstance(v, dict):
            return {k: at(j) for k, j in v.items()}
        if isinstance(v, list):
            if v and isinstance(v[0], str):  # ["Date", "..."], ["BigInt", "..."]: a typed value
                return v[1] if len(v) == 2 and not isinstance(v[1], int) else None
            return [at(j) for j in v]
        return v
    return at(0)


def _unwrap(data):
    """A superjson ({"json": ...}) or devalue (a string) payload."""
    if isinstance(data, str):
        return devalue(data)
    return data["json"] if isinstance(data, dict) and "json" in data else data


def _message(r: httpx.Response) -> str:
    try:
        error = r.json()["error"]
        if isinstance(error, str) and not error.lstrip().startswith("["):
            text = error
        else:
            text = _unwrap(error)["message"]
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        text = ""
    text = " ".join(str(text or "").split())[:500]
    if r.status_code == 401:
        return "Civitai does not accept the API key (expired, deleted or mistyped?)"
    if r.status_code == 403 and text:
        return f"Civitai refused: {text} (the API key needs full access, or write access to models and media)"
    return f"Civitai refused: {text}" if text else f"Civitai answered {r.status_code} without a reason"


class CivitaiClient:
    def __init__(self, key: str, host: str, http: httpx.Client | None = None, pause: float = 2.0):
        if host not in HOSTS:
            raise ValueError(f"not a Civitai host: {host!r}")
        if not key.isascii() or not key.isprintable() or " " in key:
            raise CivitaiError("the API key has characters no key has: copy it again")
        self.host = host
        self._key = key
        self._pause = pause
        # redirects are not followed: the key goes to this host and nowhere else
        self.http = http or httpx.Client(timeout=httpx.Timeout(30.0, read=180.0, write=180.0), follow_redirects=False)

    def _post(self, path: str, body: dict):
        try:
            r = self.http.post(f"https://{self.host}{path}", json=body, headers={"Authorization": f"Bearer {self._key}"})
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise CivitaiError(f"{self.host} cannot be reached: {type(e).__name__}") from None
        except httpx.HTTPError as e:
            raise Unanswered(f"no answer from {self.host} ({type(e).__name__})") from None
        if r.status_code >= 500 or r.status_code == 408:  # often a gateway that gave up waiting
            raise Unanswered(_message(r))
        if r.status_code != 200:
            raise CivitaiError(_message(r))
        try:
            return r.json()
        except ValueError:
            raise Unanswered(f"unexpected answer from {self.host}{path} (the site may have changed)") from None

    def call(self, procedure: str, data: dict):
        """One of the site's tRPC mutations."""
        try:
            answer = self._post(f"/api/trpc/{procedure}", {"json": data})
            try:
                return _unwrap(answer["result"]["data"])
            except (ValueError, KeyError, TypeError, IndexError, RecursionError):
                raise Unanswered(f"unexpected answer to {procedure} (the site may have changed)") from None
        except Unanswered as e:
            raise self._maybe_created(str(e)) from None

    def _maybe_created(self, problem: str) -> Unanswered:
        return Unanswered(f"{problem}. It may have been created anyway: look at your drafts on {self.host} before you "
                          "continue")

    def create(self, procedure: str, data: dict) -> int:
        """call() for something that gets an id."""
        out = self.call(procedure, data)
        if not isinstance(out, dict) or not isinstance(out.get("id"), int):
            raise self._maybe_created(f"unexpected answer to {procedure} (the site may have changed)")
        return out["id"]

    def _put(self, url: str, content, size: int, **headers) -> httpx.Response:
        """To the storage, with a signed URL: without the key, and without the URL in an error."""
        return self.http.put(url, content=content, headers={"Content-Length": str(size), **headers})

    def upload_file(self, path: Path, name: str, stopped: Callable[[], bool] = lambda: False,
                    progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
        """Upload a model file in parts; {"url", "backend"} for modelFile.create."""
        size = path.stat().st_size
        up = self._post("/api/upload", {"filename": name, "type": "model", "size": size})
        try:
            chunk, urls = int(up["chunkSize"]), sorted((int(u["partNumber"]), str(u["url"])) for u in up["urls"])
            session = {k: up[k] for k in ("bucket", "key", "uploadId")} | {"type": "model", "backend": up.get("backend")}
            if not urls or len(urls) != -(-size // chunk) or any(not u.startswith("https://") for _, u in urls):
                raise ValueError
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            raise CivitaiError("unexpected answer to the upload request (the site may have changed)") from None
        try:
            parts = []
            for i, (number, url) in enumerate(urls):
                start = i * chunk
                etag = self._part(path, url, start, min(chunk, size - start), f"part {number} of {len(urls)}", stopped,
                                  lambda done: progress(start + done, size))
                parts.append({"ETag": etag, "PartNumber": number})
            if stopped():
                raise Cancelled("cancelled")
            for attempt in range(1, TRIES + 1):
                try:
                    self._post("/api/upload/complete", session | {"parts": parts})
                    break
                except Unanswered:
                    if attempt == TRIES:
                        raise
                    time.sleep(self._pause * attempt)
        except BaseException:
            try:
                self._post("/api/upload/abort", session)  # else the stored parts stay there
            except CivitaiError:
                pass
            raise
        return {"url": urls[0][1].split("?")[0], "backend": up.get("backend")}

    def _part(self, path: Path, url: str, start: int, size: int, what: str, stopped, progress) -> str:
        def blocks():
            with open(path, "rb") as f:
                f.seek(start)
                done = 0
                while done < size:
                    if stopped():
                        raise Cancelled("cancelled")
                    block = f.read(min(BLOCK, size - done))
                    if not block:
                        raise CivitaiError("the file changed during the upload")
                    yield block
                    done += len(block)
                    progress(done)
        reason = ""
        for attempt in range(TRIES):
            if attempt:
                time.sleep(self._pause * attempt)
            if stopped():
                raise Cancelled("cancelled")
            try:
                r = self._put(url, blocks(), size)
            except httpx.HTTPError as e:
                reason = type(e).__name__
                continue
            if r.status_code == 200 and (etag := r.headers.get("ETag")):
                return etag
            reason = f"the storage answered {r.status_code}"
        raise CivitaiError(f"{what} of the file could not be uploaded: {reason}")

    def upload_image(self, path: Path) -> str:
        """Upload a PNG; its id for a post."""
        up = self._post("/api/v1/image-upload", {"filename": path.name, "contentType": "image/png"})
        uid, url = (up.get("id"), up.get("uploadURL")) if isinstance(up, dict) else (None, None)
        if not isinstance(uid, str) or not isinstance(url, str) or not url.startswith("https://"):
            raise CivitaiError("unexpected answer to the image upload (the site may have changed)")
        data = path.read_bytes()
        try:
            r = self._put(url, data, len(data), **{"Content-Type": "image/png"})
        except httpx.HTTPError as e:
            raise CivitaiError(f"{path.name} could not be uploaded: {type(e).__name__}") from None
        if r.status_code != 200:
            raise CivitaiError(f"{path.name} could not be uploaded: the storage answered {r.status_code}")
        return uid
