"""Thin synchronous client for the ComfyUI HTTP API."""
from __future__ import annotations

import mimetypes
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx


class ComfyError(RuntimeError):
    pass


class ComfyOffline(ComfyError):
    """Nothing listens on ComfyUI's port. One that only does not answer in time may still hold the graphics card."""


class JobFailed(ComfyError):
    pass


@dataclass(frozen=True)
class OutputFile:
    filename: str
    subfolder: str = ""
    type: str = "output"


@dataclass
class JobResult:
    images: dict[str, list[OutputFile]] = field(default_factory=dict)
    texts: dict[str, list[str]] = field(default_factory=dict)

    def text(self, title: str) -> str:
        values = self.texts.get(title)
        if not values:
            raise ComfyError(f"workflow produced no text output titled {title!r}")
        return "\n".join(values)


def parse_outputs(wf: dict, entry: dict) -> JobResult:
    titles = {nid: (n.get("_meta") or {}).get("title") or nid for nid, n in wf.items()}
    res = JobResult()
    for nid, out in (entry.get("outputs") or {}).items():
        title = titles.get(nid, nid)
        for key, val in out.items():
            if not isinstance(val, list) or not val:
                continue
            if key == "images":
                res.images.setdefault(title, []).extend(
                    OutputFile(i["filename"], i.get("subfolder", ""), i.get("type", "output")) for i in val
                )
            elif all(isinstance(v, str) for v in val):
                res.texts.setdefault(title, []).extend(val)
    return res


def _error_message(status: dict) -> str:
    for kind, data in status.get("messages", []):
        if kind == "execution_error":
            return f"{data.get('node_type')}: {str(data.get('exception_message', '')).strip()}"
        if kind == "execution_interrupted":
            return "job was interrupted in ComfyUI"
    return "ComfyUI reported an execution error"


def _short(text: str, limit: int = 200) -> str:
    return text if len(text) <= limit else text[:limit] + "..."


def _rejection(body: dict) -> str:
    """Readable summary of a /prompt validation failure. `details` can list every allowed value
    (e.g. every file in the input folder), so each part is shortened."""
    parts: list[str] = []
    err = body.get("error")
    parts.append(str(err.get("message", "")) if isinstance(err, dict) else str(err or ""))
    for nid, node in (body.get("node_errors") or {}).items():
        if not isinstance(node, dict):
            parts.append(f"node {nid}: {_short(str(node))}")
            continue
        for e in node.get("errors", []):
            parts.append(f"node {nid} ({node.get('class_type', '?')}): {e.get('message', '')}: {_short(str(e.get('details', '')))}")
    return "; ".join(p for p in parts if p) or "unknown error"


class ComfyClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8188", http: httpx.Client | None = None,
                 poll_interval: float = 1.0, timeout: float = 1800.0, settle: float = 1.0):
        self.http = http or httpx.Client(base_url=base_url, timeout=60.0)
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.settle = settle
        self._clean: object = object()  # the id of the last job when ComfyUI held no models (None: no job yet)
        self.client_id = uuid.uuid4().hex
        self._stop = threading.Event()  # the running chargen job was cancelled: every call fails until resume()

    def stop(self) -> None:
        """Stop the running job: queue() refuses and wait() cancels its prompt in ComfyUI (Worker stop hook)."""
        self._stop.set()

    def resume(self) -> None:
        self._stop.clear()

    def stopped(self) -> bool:
        return self._stop.is_set()

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise JobFailed("cancelled")

    def cancel_prompt(self, prompt_id: str) -> None:
        """Best effort: interrupt prompt_id if it runs, dequeue it if it waits. Never another prompt (the user's
        own ComfyUI work)."""
        try:
            r = self.http.post(f"/api/jobs/{prompt_id}/cancel")
            if r.status_code == 200:
                return
            self.http.post("/queue", json={"delete": [prompt_id]})  # older ComfyUI
            running = self.http.get("/queue").json().get("queue_running", [])
            if any(len(item) > 1 and item[1] == prompt_id for item in running):  # an old /interrupt hits any prompt
                self.http.post("/interrupt", json={"prompt_id": prompt_id})
        except (httpx.HTTPError, ValueError, AttributeError):
            pass

    def _request(self, method: str, url: str, **kw) -> httpx.Response:
        try:
            r = self.http.request(method, url, **kw)
        except httpx.ConnectError as e:
            raise ComfyOffline(f"ComfyUI unreachable: {e}") from e
        except httpx.HTTPError as e:
            raise ComfyError(f"ComfyUI unreachable: {e}") from e
        return r

    def _ok(self, method: str, url: str, **kw) -> httpx.Response:
        r = self._request(method, url, **kw)
        if r.status_code != 200:
            raise ComfyError(f"ComfyUI {method} {url} -> {r.status_code}: {r.text[:2000]}")
        return r

    def ping(self) -> bool:
        try:
            return self.http.get("/system_stats", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def version(self) -> str:
        """ComfyUI's version ("" when it does not say)."""
        try:
            return str(self._ok("GET", "/system_stats", timeout=5.0).json().get("system", {}).get("comfyui_version", ""))
        except (ComfyError, ValueError, AttributeError):
            return ""

    def free_memory(self) -> None:
        """Ask ComfyUI to unload its models and free VRAM (it reloads them on the next job)."""
        self._ok("POST", "/free", json={"unload_models": True, "free_memory": True})

    # ---------- handing the card to the AI's model (Pipeline._llm_turn) ----------
    # How much ComfyUI holds cannot be asked: torch_vram_total said 0.1 GB with 9.2 GB loaded (2026-12-17), and the
    # device's own number includes every other program. So: a job has run since the last release, or not.
    def _finished(self, n: int) -> list[str]:
        """The ids of the last n finished jobs, the newest last (the user's own too)."""
        return list(self._ok("GET", "/history", params={"max_items": n}).json())

    def _busy(self) -> bool:
        q = self._ok("GET", "/queue").json()
        return bool(q.get("queue_running") or q.get("queue_pending"))

    def holds_models(self) -> bool:
        """Whether a job that may have loaded models runs or waits, or has finished since release(). The queue is asked
        first: a job is in the history only when it has ended, also one that was stopped."""
        return self._busy() or (self._finished(1) or [None])[-1] != self._clean

    def run_on_cpu(self, wf: dict) -> JobResult:
        """run() for a job that loads nothing onto the card (the tagger): ComfyUI stays released."""
        prompt_id = self.queue(wf)
        res = parse_outputs(wf, self.wait(prompt_id))
        if ([x for x in self._finished(2) if x != prompt_id] or [None])[-1] == self._clean:
            self._clean = prompt_id
        return res

    def release(self) -> None:
        """Unload ComfyUI's models and wait until they have left the card: /free only sets a flag, and Basalt plans with
        the VRAM that is free when it loads. The user's own ComfyUI jobs are waited for first."""
        while True:
            self._check_stop()
            if not self._busy():
                newest = (self._finished(1) or [None])[-1]
                self.free_memory()
                self._settle()
                if not self._busy() and (self._finished(1) or [None])[-1] == newest:
                    self._clean = newest
                    return
            time.sleep(min(self.poll_interval, 0.5))

    def free_for_training(self) -> None:
        """free_memory(), then wait until the models have left the card: a training measures the VRAM that is left
        right after. Unlike release(), the user's own jobs are not waited for (the training could not be cancelled
        while it waits)."""
        self.free_memory()
        self._settle()

    def _settle(self) -> None:
        """Until the card's used VRAM has not dropped for `settle` seconds (it takes 0.2 s)."""
        low, since = None, time.monotonic()
        while time.monotonic() - since < self.settle:
            self._check_stop()
            try:
                d = self._ok("GET", "/system_stats", timeout=5.0).json()["devices"][0]
                used = d["vram_total"] - d["vram_free"]
            except (ValueError, KeyError, IndexError, TypeError):
                return  # no card
            if low is None or used < low - 2**26:
                low, since = used, time.monotonic()
            time.sleep(min(self.poll_interval, 0.1))

    def folder_paths(self) -> dict[str, list[str]]:
        """ComfyUI's model folders by type (the endpoint its own frontend uses)."""
        return self._ok("GET", "/internal/folder_paths").json()

    def object_info(self) -> dict:
        return self._ok("GET", "/object_info").json()

    def node_info(self, node_class: str) -> dict:
        """/object_info for one node type: small, so a page can ask for it (short timeout)."""
        return self._ok("GET", f"/object_info/{node_class}", timeout=5.0).json()

    def lora_metadata(self, name: str) -> dict:
        """A LoRA file's safetensors metadata ({} when it has none: ComfyUI answers 404)."""
        r = self._request("GET", "/view_metadata/loras", params={"filename": name}, timeout=15.0)
        if r.status_code == 404:
            return {}
        if r.status_code != 200:  # not "no metadata": the adults-only guard reads the training tags
            raise ComfyError(f"ComfyUI /view_metadata/loras {name} -> {r.status_code}: {r.text[:200]}")
        try:
            data = r.json()
        except ValueError as e:
            raise ComfyError(f"ComfyUI /view_metadata/loras {name}: no JSON") from e
        return data if isinstance(data, dict) else {}

    def upload_image(self, path: Path | str, name: str) -> str:
        path = Path(path)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        r = self._ok("POST", "/upload/image", files={"image": (name, path.read_bytes(), mime)},
                     data={"overwrite": "true", "type": "input"})
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def queue(self, wf: dict) -> str:
        self._check_stop()
        r = self._request("POST", "/prompt", json={"prompt": wf, "client_id": self.client_id})
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code != 200:
            raise ComfyError(f"ComfyUI rejected the workflow: {_rejection(body) if body else _short(r.text, 500)}")
        if body.get("node_errors"):
            # ComfyUI queues a prompt if *any* output validates; this app needs all of them.
            self._delete_queued(body["prompt_id"])
            raise ComfyError(f"ComfyUI rejected part of the workflow: {_rejection(body)}")
        return body["prompt_id"]

    def _delete_queued(self, prompt_id: str) -> None:
        try:
            self.http.post("/queue", json={"delete": [prompt_id]})
        except httpx.HTTPError:
            pass  # best effort; the caller raises the real error

    def _in_queue(self, prompt_id: str) -> bool:
        q = self._ok("GET", "/queue").json()
        return any(len(item) > 1 and item[1] == prompt_id
                   for key in ("queue_running", "queue_pending") for item in q.get(key, []))

    def history(self, prompt_id: str) -> dict | None:
        return self._ok("GET", f"/history/{prompt_id}").json().get(prompt_id)

    def wait(self, prompt_id: str) -> dict:
        deadline = time.monotonic() + self.timeout
        while True:
            if self._stop.is_set():
                self.cancel_prompt(prompt_id)
                raise JobFailed("cancelled")
            entry = self.history(prompt_id)
            if not entry and not self._in_queue(prompt_id):
                # Not finished and not queued: either it just finished, or the user deleted it in ComfyUI.
                entry = self.history(prompt_id)
                if not entry:
                    raise JobFailed("job was removed from the ComfyUI queue before it ran")
            if entry:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    raise JobFailed(_error_message(status))
                if status.get("completed"):
                    return entry
            if time.monotonic() > deadline:
                raise ComfyError(f"timed out waiting for ComfyUI job {prompt_id}")
            time.sleep(self.poll_interval)

    def download(self, f: OutputFile) -> bytes:
        return self._ok("GET", "/view", params={"filename": f.filename, "subfolder": f.subfolder, "type": f.type}).content

    def run(self, wf: dict, on_queued: Callable[[str], None] | None = None) -> JobResult:
        prompt_id = self.queue(wf)
        if on_queued:
            on_queued(prompt_id)
        return parse_outputs(wf, self.wait(prompt_id))
