"""The Basalt client against a fake server (httpx.MockTransport): no GPU, no process."""
import base64
import io
import json
import math
import threading
import time

import httpx
import pytest
from PIL import Image

from chargen.basalt import MAX_PIXELS, Basalt, BasaltError, BasaltStopped
from chargen.settings import BASALT_DEFAULTS, basalt_settings, save_settings
from tests.conftest import png_bytes


def sse(*texts, error=None) -> str:
    lines = [": keep-alive", ""]
    lines += [x for t in texts for x in ("data: " + json.dumps({"choices": [{"delta": {"content": t}}]}), "")]
    if error:
        lines += ["data: " + json.dumps({"error": {"message": error}}), ""]
    return "\n".join([*lines, "data: [DONE]", "", ""])


class Server:
    """What a Basalt server answers; up=False refuses connections until something starts it."""

    def __init__(self, up=True):
        self.up, self.health = up, {"service": "basalt", "model": "qwen4", "loaded": True}
        self.reply: httpx.Response | None = None
        self.unloads = [(200, {"status": "unloaded"})]
        self.calls: list[tuple[str, dict]] = []
        self.hold: threading.Event | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if not self.up:
            raise httpx.ConnectError("refused", request=request)
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json=self.health)
        self.calls.append((path, json.loads(request.content)))
        if path == "/v1/unload":
            code, body = self.unloads.pop(0) if len(self.unloads) > 1 else self.unloads[0]
            return httpx.Response(code, json=body)
        if self.hold:
            self.hold.wait(5)
        return self.reply or httpx.Response(200, text=sse("ye", "s"), headers={"content-type": "text/event-stream"})


class Proc:
    def __init__(self, code=None):
        self.code, self.pid = code, 4711

    def poll(self):
        return self.code


@pytest.fixture
def server():
    return Server()


@pytest.fixture
def home(tmp_path):
    """A Basalt folder with its program and a pack."""
    d = tmp_path / "basalt"
    (d / "bin").mkdir(parents=True)
    (d / "models").mkdir()
    (d / "bin" / "basalt.exe").write_bytes(b"x")
    (d / "models" / "q.basalt").write_bytes(b"x")
    return d


@pytest.fixture
def make(tmp_path, home, server):
    made = []

    def build(launch=None, **kw):
        ended = []
        b = Basalt(tmp_path / "projects", {"dir": str(home), "model": "models/q.basalt", "port": 8080},
                   http=httpx.Client(base_url="http://basalt", transport=httpx.MockTransport(server)),
                   launch=launch or (lambda cmd, log: pytest.fail("must not start a server")),
                   end=ended.append, poll=0.01, **kw)
        b.ended = ended
        made.append(b)
        return b
    return build


# ---------- settings ----------
def test_settings_defaults_and_overrides(tmp_path):
    assert basalt_settings(tmp_path) == {"dir": BASALT_DEFAULTS["dir"], "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
                                         "port": 8080}
    save_settings(tmp_path, {"basalt": {"port": 9000, "dir": 5, "model": ""}})
    got = basalt_settings(tmp_path)
    assert got["port"] == 9000 and got["dir"] == BASALT_DEFAULTS["dir"] and got["model"].endswith("NVFP4.basalt")


def test_problems_name_what_is_missing(make, home):
    b = make()
    assert b.problems() == []
    (home / "models" / "q.basalt").unlink()
    assert "q.basalt" in b.problems()[0]
    (home / "bin" / "basalt.exe").unlink()
    assert any("basalt.exe" in p for p in b.problems())


# ---------- asking ----------
def test_ask_sends_text_and_image_without_thinking(make, server, tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(png_bytes((8, 8)))
    assert make().ask("Is it red?", img, max_tokens=8) == "yes"
    path, body = server.calls[0]
    assert path == "/v1/chat/completions"
    assert (body["model"], body["max_tokens"], body["temperature"], body["reasoning_effort"], body["stream"]) == (
        "qwen4", 8, 0, "none", True)
    image, text = body["messages"][0]["content"]
    assert text == {"type": "text", "text": "Is it red?"}
    head, data = image["image_url"]["url"].split(",")
    assert head == "data:image/png;base64" and base64.b64decode(data) == img.read_bytes()


def test_ask_without_an_image_sends_only_text(make, server):
    make().ask("Can boots be seen in a portrait?")
    assert server.calls[0][1]["messages"] == [{"role": "user", "content": "Can boots be seen in a portrait?"}]


def test_system_prompt_thinking_and_schema(make, server):
    make().ask("Describe it", max_tokens=100, system="Be exact.", think=True, schema={"type": "object"})
    body = server.calls[0][1]
    assert body["messages"][0] == {"role": "system", "content": "Be exact."}
    assert body["messages"][1]["role"] == "user" and body["reasoning_effort"] == "low" and body["max_tokens"] == 1600
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}


def certain(**words) -> httpx.Response:
    top = [{"token": w, "logprob": math.log(p)} for w, p in words.items()]
    chunk = {"choices": [{"delta": {"content": "x"}, "logprobs": {"content": [{"token": "x", "top_logprobs": top}]}}]}
    return httpx.Response(200, text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")


def test_certainty_is_the_share_of_yes(make, server):
    server.reply = certain(Yes=0.5, yes=0.1, No=0.2, maybe=0.1)
    assert make().certainty("Is it red?", system="Look.") == pytest.approx(0.75)
    body = server.calls[0][1]
    assert body["logprobs"] is True and body["top_logprobs"] == 20 and body["messages"][0]["content"] == "Look."


def test_certainty_looks_past_bold_marks(make, server):
    """Real run 2026-12-17: "**Yes.**" in 8 of 107 answers."""
    bold, word = certain(**{"**": 0.6, "Yes": 0.3}).text, certain(Yes=0.9, No=0.1).text
    server.reply = httpx.Response(200, text=bold.replace("data: [DONE]\n\n", "") + word)
    assert make().certainty("x") == pytest.approx(0.9)


def test_certainty_is_none_when_the_answer_is_neither(make, server):
    server.reply = certain(I=0.8, Yes=0.1)
    assert make().certainty("x") is None
    server.reply = httpx.Response(200, text=sse("yes"))  # a server without logprobs
    with pytest.raises(BasaltError, match="no answer"):
        make().certainty("x")


@pytest.mark.parametrize("reply, words", [
    (httpx.Response(503, json={"error": {"message": "not enough VRAM"}}), "not enough VRAM"),
    (httpx.Response(500, text="oops"), "500"),
    (httpx.Response(200, text=sse("ye", error="the engine died")), "the engine died"),
    (httpx.Response(200, text=sse()), "no answer"),
    (httpx.Response(200, text="data: {broken\n\n"), "unreadable"),
])
def test_failed_replies_say_why(make, server, reply, words):
    server.reply = reply
    with pytest.raises(BasaltError, match=words):
        make().ask("x")


def test_stop_ends_a_request_that_waits_and_resume_undoes_it(make, server):
    server.hold = threading.Event()
    b = make()
    threading.Timer(0.1, b.stop).start()
    t = time.monotonic()
    with pytest.raises(BasaltStopped, match="cancelled"):
        b.ask("x")
    assert time.monotonic() - t < 2
    server.hold.set()
    with pytest.raises(BasaltStopped):
        b.ask("x")
    b.resume()
    assert b.ask("x") == "yes"


# ---------- the server ----------
def test_starts_the_server_when_nothing_answers(make, server, home, tmp_path):
    server.up = False
    started = []

    def launch(cmd, log):
        started.append(cmd)
        server.up = True
        return Proc()
    b = make(launch)
    assert b.ask("x") == "yes" and b.ask("y") == "yes"
    assert len(started) == 1
    assert started[0][:3] == [str(home / "bin" / "basalt.exe"), "serve", "--config"]
    cfg = json.loads(open(started[0][3], encoding="utf-8").read())
    assert cfg["server"] == {"host": "127.0.0.1", "port": 8080, "lazy": True}
    (entry,) = cfg["models"]
    assert entry["model"] == (home / "models" / "q.basalt").as_posix()
    assert (entry["alias"], entry["vision"], entry["kv"], entry["max-context"], entry["idle-unload"]) == (
        "qwen4", "dynamic", "fp16", 8192, 120)
    b.close()
    assert [p.pid for p in b.ended] == [4711]


def test_a_server_that_was_there_is_used_and_not_ended(make):
    b = make()
    b.ask("x")
    b.close()
    assert b.ended == []


def test_a_server_that_ends_at_once_shows_its_last_lines(make, server):
    server.up = False

    def launch(cmd, log):
        log.write_text("one\nbad config: kv\n", encoding="utf-8")
        return Proc(code=1)
    with pytest.raises(BasaltError, match="bad config: kv"):
        make(launch).ask("x")


def test_a_server_that_never_answers_is_ended(make, server):
    server.up = False
    b = make(lambda cmd, log: Proc(), start_timeout=0.05)
    with pytest.raises(BasaltError, match="did not answer"):
        b.ask("x")
    assert len(b.ended) == 1


def test_a_missing_pack_is_reported_before_anything_starts(make, server, home):
    server.up = False
    (home / "models" / "q.basalt").unlink()
    with pytest.raises(BasaltError, match="q.basalt"):
        make().ask("x")


def test_another_program_on_the_port_is_an_error(make, server):
    server.health = {"status": "ok"}
    with pytest.raises(BasaltError, match="another program"):
        make().ask("x")
    assert server.calls == []


# ---------- giving the GPU back ----------
def test_unload_waits_for_the_confirmation(make, server):
    server.unloads = [(409, {"error": {"message": "busy"}}), (200, {"status": "unloaded"})]
    make().unload()
    assert [c for c, _ in server.calls] == ["/v1/unload"] * 2


def test_unload_looks_for_a_server_only_when_it_may_hold_a_model(make, server):
    """A server that does not run costs 2 s to look for on Windows, and every render unloads first."""
    b = make()
    b.unload()
    b.unload()
    assert len(server.calls) == 1
    b.unload(sure=True)
    b.ask("x")
    b.unload()
    assert [c for c, _ in server.calls].count("/v1/unload") == 3


def test_unload_accepts_a_model_that_is_not_loaded(make, server):
    server.unloads = [(200, {"status": "not loaded"})]
    make().unload()


def test_unload_without_a_server_does_nothing(make, server):
    server.up = False
    make().unload()
    server.up = True
    server.unloads = [(401, {"error": {"message": "no"}})]  # the user's own server, with a key
    make().unload()
    server.health = {"status": "another program"}
    for code in (404, 200, 500):
        server.unloads = [(code, {"x": 1})]
        make().unload()


@pytest.mark.parametrize("answer", [(503, {"error": {"message": "stuck"}}), (200, {"status": "unsupported"})])
def test_an_unconfirmed_unload_raises(make, server, answer):
    server.unloads = [answer]
    with pytest.raises(BasaltError):
        make().unload()


def test_a_model_that_stays_busy_raises(make, server):
    server.unloads = [(409, {"error": {"message": "a request is running"}})]
    with pytest.raises(BasaltError, match="a request is running"):
        make(unload_timeout=0.05).unload()


def started(make, server, **kw):
    """A client whose server is its own."""
    server.up = False

    def launch(cmd, log):
        server.up = True
        return Proc()
    b = make(launch=launch, **kw)
    b.ask("x")
    return b


@pytest.mark.parametrize("answer", [(503, {"error": {"message": "stuck"}}), (409, {"error": {"message": "busy"}})])
def test_our_own_server_is_ended_when_it_does_not_unload(make, server, answer):
    b = started(make, server, unload_timeout=0.05)
    server.unloads = [answer]
    b.unload()
    assert len(b.ended) == 1
    server.calls.clear()
    b.unload()  # the card is free: nothing to ask
    assert server.calls == []


def test_a_server_that_is_too_slow_to_answer_may_hold_the_model(make, server):
    b = make()

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)
    b.http = httpx.Client(base_url="http://basalt", transport=httpx.MockTransport(slow))
    for _ in range(2):  # it is not forgotten after the first failure
        with pytest.raises(BasaltError, match="slow"):
            b.unload()


def stopped_question(b, server):
    """A question that was stopped while the server goes on loading for it."""
    server.hold = threading.Event()
    threading.Timer(0.1, b.stop).start()
    with pytest.raises(BasaltStopped):
        b.ask("x")
    b.resume()


def test_an_unload_during_a_stopped_question_is_not_final(make, server):
    """Basalt says "unloaded" between two steps of the request, then loads again for it."""
    b = make()
    stopped_question(b, server)
    server.calls.clear()
    threading.Timer(0.2, server.hold.set).start()
    t = time.monotonic()
    b.unload()
    assert time.monotonic() - t > 0.15 and not b._pending()
    assert len(server.calls) > 1  # asked again after the request had ended


def test_after_a_stopped_question_our_own_server_is_ended_at_once(make, server):
    b = started(make, server)
    stopped_question(b, server)
    b.unload()
    assert len(b.ended) == 1
    server.hold.set()


def test_a_waiting_unload_can_be_stopped_and_is_done_by_the_next_job(make, server):
    b = make()
    server.unloads = [(409, {"error": {"message": "busy"}})]
    threading.Timer(0.1, b.stop).start()
    with pytest.raises(BasaltStopped):
        b.unload()
    b.resume()
    server.unloads = [(200, {"status": "unloaded"})]
    server.calls.clear()
    b.unload()
    assert len(server.calls) == 1


# ---------- the image ----------
def sent(server):
    url = server.calls[-1][1]["messages"][-1]["content"][0]["image_url"]["url"]
    return url, Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def test_a_huge_image_is_shrunk_to_fit_the_context(make, server, tmp_path):
    (tmp_path / "big.png").write_bytes(png_bytes((3000, 4500)))
    make().ask("x", tmp_path / "big.png")
    _, im = sent(server)
    assert im.width * im.height <= MAX_PIXELS and abs(im.height / im.width - 1.5) < 0.01


def test_a_phone_picture_stands_upright_and_transparency_is_white(make, server, tmp_path):
    im = Image.new("RGB", (60, 40))
    exif = im.getexif()
    exif[0x0112] = 6
    im.save(tmp_path / "phone.jpg", exif=exif)
    make().ask("x", tmp_path / "phone.jpg")
    assert sent(server)[1].size == (40, 60)
    Image.new("RGBA", (40, 40), (0, 0, 0, 0)).save(tmp_path / "clear.png")
    make().ask("x", tmp_path / "clear.png")
    assert sent(server)[1].getpixel((5, 5)) == (255, 255, 255)
