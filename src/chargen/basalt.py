"""Client for Basalt (design 2026-12-17), the local engine that runs the vision model. Chargen starts the server when
it is first needed and ends it on exit; a server that already answers on the port is used and left running. The model
is loaded by the first question and unloaded by unload(), as it does not fit on the card next to ComfyUI's."""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import mimetypes
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import httpx
from PIL import Image, ImageOps

log = logging.getLogger("chargen.basalt")

ALIAS = "qwen4"
IDLE_UNLOAD = 120  # seconds; the user's own ComfyUI work gets the card back
MAX_CONTEXT = 8192
MAX_PIXELS = 4_000_000  # a token per 32x32 pixels: more would leave no room for the prompt and the answer
THINKING_ROOM = 1500  # tokens on top of the answer's when the model may think first


class BasaltError(RuntimeError):
    pass


class BasaltStopped(BasaltError):
    """The running chargen job was cancelled."""


def _kill_on_close_job(proc: subprocess.Popen) -> int | None:
    """A Windows job object around proc that ends it and its children when chargen ends, however it ends. The handle
    has to stay open. None when Windows refuses (close() still ends the server then)."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    k.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    k.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    job = k.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (job and k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            and k.AssignProcessToJobObject(job, int(proc._handle))):
        return job
    log.warning("no job object for the Basalt server (Windows error %s): it may outlive a crash of chargen",
                ctypes.get_last_error())
    return None


def _launch(cmd: list[str], log_file: Path) -> subprocess.Popen:
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with open(log_file, "wb") as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=flags)
    if os.name == "nt":
        proc.chargen_job = _kill_on_close_job(proc)  # kept with the process: closing the handle ends it
    return proc


def _end(proc) -> None:
    """Ends it and waits until it is gone: only then is its VRAM free."""
    from .training import _kill_tree
    _kill_tree(proc)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired as e:
        raise BasaltError("the Basalt server could not be ended") from e


def _image_url(path: Path) -> str:
    """The image as the model gets it: the file itself, or upright, on white and at most MAX_PIXELS where it is not."""
    from .export import flatten_on_white
    data, mime = path.read_bytes(), mimetypes.guess_type(path.name)[0] or "image/png"
    with Image.open(io.BytesIO(data)) as im:
        shrink = (MAX_PIXELS / (im.width * im.height)) ** 0.5
        if shrink < 1 or im.getexif().get(0x0112, 1) != 1 or "A" in im.getbands() or "transparency" in im.info:
            im = flatten_on_white(ImageOps.exif_transpose(im))
            if shrink < 1:
                im = im.resize((int(im.width * shrink), int(im.height * shrink)), Image.LANCZOS)
            out = io.BytesIO()
            im.save(out, "PNG")
            data, mime = out.getvalue(), "image/png"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _message(status: int, text: str) -> str:
    try:
        err = json.loads(text).get("error")
        message = err.get("message") if isinstance(err, dict) else err
    except (ValueError, AttributeError):
        message = None
    return str(message) if message else f"HTTP {status}: {text[:300]}"


class Basalt:
    def __init__(self, root: Path | str, settings: dict, http: httpx.Client | None = None,
                 launch: Callable = _launch, end: Callable = _end, poll: float = 0.25,
                 start_timeout: float = 90.0, unload_timeout: float = 120.0, timeout: float = 600.0):
        """settings: settings.basalt_settings(root). timeout: the longest silence of a request, incl. the model's load."""
        self.root = Path(root)
        self.port = settings["port"]
        self.exe = Path(settings["dir"]) / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
        self.model = Path(settings["dir"]) / settings["model"]  # an absolute model path stays as it is
        self.http = http or httpx.Client(base_url=f"http://127.0.0.1:{self.port}",
                                         timeout=httpx.Timeout(timeout, connect=3.0), trust_env=False)
        self._launch, self._end = launch, end
        self._poll, self._start_timeout, self._unload_timeout = poll, start_timeout, unload_timeout
        self._proc = None
        self._maybe_loaded = True  # our model may be on the card (at first: that of another chargen process)
        self._abandoned: threading.Thread | None = None  # a stopped question's request that may still be running
        self._lock = threading.Lock()  # one start at a time, and none while close() runs
        self._stop = threading.Event()

    # ---------- cancelling (as ComfyClient) ----------
    def stop(self) -> None:
        """Stop the running request: every call fails until resume()."""
        self._stop.set()

    def resume(self) -> None:
        self._stop.clear()

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise BasaltStopped("cancelled")

    # ---------- the server ----------
    def problems(self) -> list[str]:
        """What is missing for a server of our own."""
        out = []
        if not self.exe.is_file():
            out.append(f"Basalt is not installed: {self.exe} does not exist")
        if not self.model.is_file():
            out.append(f"Basalt's model is missing (or still downloading): {self.model}")
        return out

    def _health(self) -> dict | None:
        """None when nothing answers on the port; BasaltError when it is not Basalt."""
        try:
            r = self.http.get("/health", timeout=5.0)
        except httpx.HTTPError:
            return None
        try:
            body = r.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or body.get("service") != "basalt":
            raise BasaltError(f"another program answers on port {self.port}: set another port for Basalt")
        return body

    def _config(self) -> Path:
        folder = self.root / "_basalt"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "config.json"
        path.write_text(json.dumps({
            "version": 2,
            "models": [{"model": self.model.resolve().as_posix(), "alias": ALIAS, "vision": "dynamic", "kv": "fp16",
                        "max-context": MAX_CONTEXT, "idle-unload": IDLE_UNLOAD}],
            "server": {"host": "127.0.0.1", "port": self.port, "lazy": True}}, indent=2), encoding="utf-8")
        return path

    def _log_tail(self, lines: int = 8) -> str:
        try:
            text = (self.root / "_basalt" / "server.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.strip().splitlines()[-lines:])

    def _ensure_server(self) -> str:
        """The name of the model to ask, with a server running."""
        with self._lock:
            self._check_stop()
            health = self._health()
            if health is None:
                if problems := self.problems():
                    raise BasaltError("; ".join(problems))
                health = self._start()
            self._maybe_loaded = True
            return str(health.get("model") or ALIAS)

    def _start(self) -> dict:
        self._end_own()  # one that no longer answers
        log.info("starting the Basalt server on port %s", self.port)
        proc = self._launch([str(self.exe), "serve", "--config", str(self._config())],
                            self.root / "_basalt" / "server.log")
        self._proc = proc
        until = time.monotonic() + self._start_timeout
        while time.monotonic() < until:
            self._check_stop()
            if (code := proc.poll()) is not None:
                self._proc = None
                raise BasaltError(f"the Basalt server ended at once (code {code}):\n{self._log_tail()}")
            health = self._health()
            if health is not None and health.get("status") != "starting":
                return health
            self._stop.wait(self._poll)
        self._end_own()
        raise BasaltError(f"the Basalt server did not answer within {self._start_timeout:.0f} s:\n{self._log_tail()}")

    def _end_own(self) -> None:
        if self._own():
            self._end(self._proc)
        self._proc = None

    def _own(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self) -> None:
        """End the server if it is ours."""
        with self._lock:
            try:
                self._end_own()
            except BasaltError as e:  # the job object ends it with chargen
                log.warning("%s", e)

    # ---------- asking ----------
    def ask(self, prompt: str, image: Path | None = None, max_tokens: int = 512, system: str | None = None,
            think: bool = False, schema: dict | None = None) -> str:
        """The model's answer to a text, or to a text about one image. The first question loads the model. think: a
        short reasoning first, not part of the answer. schema: a JSON schema the answer keeps to."""
        extra: dict = {"max_tokens": max_tokens}
        if think:
            extra = {"max_tokens": max_tokens + THINKING_ROOM, "reasoning_effort": "low"}
        if schema:
            extra["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        text = "".join((c.get("delta") or {}).get("content") or "" for c in self._send(prompt, image, system, extra))
        if not text.strip():
            raise BasaltError("Basalt gave no answer")
        return text.strip()

    def certainty(self, prompt: str, image: Path | None = None, system: str | None = None) -> float | None:
        """How sure the model is of "yes" to a yes/no question, 0 to 1; None when neither word is likely."""
        tokens = [t for c in self._send(prompt, image, system, {"max_tokens": 4, "logprobs": True, "top_logprobs": 20})
                  for t in (c.get("logprobs") or {}).get("content") or []]
        if not tokens:
            raise BasaltError("Basalt gave no answer")
        for token in tokens:  # the first place where yes or no is likely decides: it may write "**Yes**"
            said = {"yes": 0.0, "no": 0.0}
            for t in token.get("top_logprobs") or []:
                if (word := t["token"].strip().lower()) in said:
                    said[word] += math.exp(t["logprob"])
            if (total := sum(said.values())) >= 0.5:
                return said["yes"] / total
        return None

    def _send(self, prompt: str, image: Path | None, system: str | None, extra: dict) -> list[dict]:
        """The streamed choices of one request."""
        model = self._ensure_server()
        content: str | list = prompt
        if image is not None:
            content = [{"type": "image_url", "image_url": {"url": _image_url(Path(image))}},
                       {"type": "text", "text": prompt}]
        messages = [{"role": "system", "content": system}] if system else []
        body = {"model": model, "messages": [*messages, {"role": "user", "content": content}], "temperature": 0,
                "reasoning_effort": "none", "stream": True, **extra}
        # in a thread: the server is silent while the model loads, and a cancel must not wait for that
        result: dict = {}
        done, left = threading.Event(), threading.Event()

        def run():
            try:
                result["choices"] = self._stream(body, left)
            except Exception as e:
                result["error"] = e
            done.set()
        thread = threading.Thread(target=run, daemon=True, name="chargen-basalt")
        thread.start()
        while not done.wait(0.05):
            if self._stop.is_set():
                left.set()  # it hangs up at its next line; until then the server may still load the model for it
                self._abandoned = thread
                raise BasaltStopped("cancelled")
        if "error" in result:
            raise result["error"]
        return result["choices"]

    def _stream(self, body: dict, left: threading.Event) -> list[dict]:
        choices: list[dict] = []
        if left.is_set():
            return choices
        try:
            with self.http.stream("POST", "/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise BasaltError("Basalt: " + _message(r.status_code, r.read().decode("utf-8", "replace")))
                for line in r.iter_lines():
                    if left.is_set():
                        break
                    if not line.startswith("data:") or (data := line[5:].strip()) == "[DONE]":
                        continue
                    event = json.loads(data)
                    if "error" in event:
                        raise BasaltError("Basalt: " + _message(200, data))
                    choices += event.get("choices") or []
        except httpx.HTTPError as e:
            raise BasaltError(f"the connection to Basalt broke: {e or type(e).__name__}") from e
        except (ValueError, AttributeError, TypeError) as e:
            raise BasaltError(f"unreadable reply from Basalt: {e}") from e
        return choices

    # ---------- giving the GPU back ----------
    def unload(self, sure: bool = False) -> None:
        """Free the model's VRAM; returns once that is certain: Basalt confirms it, or a server of our own that does not
        is ended. BasaltError when neither works: nothing else may use the card then. Free when nothing was asked since
        the last one (looking for a server that does not run takes 2 s on Windows); sure: look anyway. After a stop() in
        between, the next call does it."""
        if not (self._maybe_loaded or sure):
            return
        self._maybe_loaded = True
        try:
            if self._own() and self._pending():  # a stopped question: the model may still be loading, even after a "yes"
                raise BasaltError("a stopped request is still running")
            self._unload()
        except BasaltStopped:
            raise
        except BasaltError as e:
            if not self._own():
                raise
            log.info("ending the Basalt server to free its VRAM: %s", e)
            with self._lock:
                self._end_own()
        self._maybe_loaded, self._abandoned = False, None

    def _another_program(self) -> bool:
        try:
            self._health()
            return False
        except BasaltError:
            return True

    def _pending(self) -> bool:
        return self._abandoned is not None and self._abandoned.is_alive()

    def _unload(self) -> None:
        until = time.monotonic() + self._unload_timeout
        while True:
            self._check_stop()
            pending = self._pending()  # looked at first: only an unload after its end is final
            try:
                r = self.http.post("/v1/unload", json={}, timeout=httpx.Timeout(20.0, connect=5.0))
            except httpx.ConnectError:
                return  # no server
            except httpx.HTTPError as e:
                if self._another_program():
                    return
                raise BasaltError(f"Basalt did not confirm that its model is unloaded: {e or type(e).__name__}") from e
            if r.status_code in (401, 403):
                return  # the user's own server, whose key we do not have: it holds no model of ours
            try:
                status = r.json().get("status") if r.status_code == 200 else None
            except (ValueError, AttributeError):
                status = None
            if status in ("unloaded", "not loaded"):
                if not pending:
                    return
            elif r.status_code != 409:
                if self._another_program():
                    return
                raise BasaltError("Basalt did not unload its model: " + _message(r.status_code, r.text))
            if time.monotonic() >= until:
                raise BasaltError("Basalt did not unload its model: " + (
                    "a stopped request is still running" if pending else _message(r.status_code, r.text)))
            self._stop.wait(self._poll)
