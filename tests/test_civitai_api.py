"""The Civitai client against a fake server (no test reaches the network)."""
import json

import httpx
import pytest

from chargen.civitai_api import CivitaiClient, CivitaiError, devalue

KEY = "secret-key-123"


class FakeSite:
    """civitai.red and the storage its upload URLs point at."""
    def __init__(self, chunk=10):
        self.requests: list[httpx.Request] = []
        self.parts: dict[str, bytes] = {}
        self.chunk = chunk
        self.answers: dict[str, object] = {}  # path -> Response or exception, instead of the normal answer
        self.next_id = 100

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        path = request.url.path
        if (a := self.answers.get(path)) is not None:
            a = a.pop(0) if isinstance(a, list) else a
            if isinstance(a, Exception):
                raise a
            if a is not None:
                return a
        if request.url.host == "storage.example":
            self.parts[str(request.url.path)] = request.content
            return httpx.Response(200, headers={"ETag": f'"{path}"'})
        body = json.loads(request.content) if request.content else {}
        if path == "/api/upload":
            n = -(-body["size"] // self.chunk)
            return httpx.Response(200, json={
                "urls": [{"url": f"https://storage.example/p{i}?sig=x", "partNumber": i} for i in range(1, n + 1)],
                "bucket": "b", "key": "k", "uploadId": "u", "chunkSize": self.chunk, "backend": "b2"})
        if path == "/api/v1/image-upload":
            self.next_id += 1
            return httpx.Response(200, json={"id": f"uuid-{self.next_id}", "uploadURL": f"https://storage.example/i{self.next_id}?sig=x"})
        if path.startswith("/api/trpc/"):
            self.next_id += 1
            return httpx.Response(200, json={"result": {"data": {"json": {"id": self.next_id}}}})
        return httpx.Response(200, json={})

    def client(self, host="civitai.red"):
        return CivitaiClient(KEY, host, http=httpx.Client(transport=httpx.MockTransport(self)), pause=0)

    def calls(self) -> list[str]:
        return [r.url.path for r in self.requests if r.url.host != "storage.example"]

    def body(self, path: str) -> dict:
        return json.loads(next(r for r in self.requests if r.url.path == path).content)


@pytest.fixture
def site():
    return FakeSite()


def test_call_sends_the_key_and_unwraps_the_answer(site):
    assert site.client().call("model.upsert", {"name": "x"}) == {"id": 101}
    r = site.requests[0]
    assert str(r.url) == "https://civitai.red/api/trpc/model.upsert" and json.loads(r.content) == {"json": {"name": "x"}}
    assert r.headers["authorization"] == f"Bearer {KEY}"


def test_devalue_answers(site):
    text = '[{"id":1,"name":2,"none":-1,"at":3,"tags":4},7,"x",["Date","2026-12-14"],[2,1]]'
    assert devalue(text) == {"id": 7, "name": "x", "none": None, "at": "2026-12-14", "tags": ["x", 7]}
    site.answers["/api/trpc/model.upsert"] = httpx.Response(200, json={"result": {"data": text}})
    assert site.client().call("model.upsert", {})["id"] == 7


@pytest.mark.parametrize("status, body, expected", [
    (400, {"error": {"json": {"message": "Model cannot have multiple categories."}}}, "multiple categories"),
    (400, {"error": '[{"message":1},"Mature content is not permitted."]'}, "Mature content is not permitted"),
    (401, {"error": "Unauthorized"}, "does not accept the API key"),
    (403, {"error": {"json": {"message": "Insufficient scope"}}}, "Insufficient scope"),
    (503, "<html>down</html>", "503"),
])
def test_errors_are_readable(site, status, body, expected):
    site.answers["/api/trpc/model.upsert"] = (httpx.Response(status, json=body) if not isinstance(body, str)
                                              else httpx.Response(status, text=body))
    with pytest.raises(CivitaiError, match=expected) as e:
        site.client().call("model.upsert", {})
    assert KEY not in str(e.value) and "<html>" not in str(e.value)


def test_a_lost_answer_says_the_draft_may_exist(site):
    site.answers["/api/trpc/model.upsert"] = httpx.ReadTimeout("timed out")
    with pytest.raises(CivitaiError, match="may have been created"):
        site.client().call("model.upsert", {})


def test_an_unexpected_answer_is_an_error(site):
    site.answers["/api/trpc/model.upsert"] = httpx.Response(200, text="<html>")
    with pytest.raises(CivitaiError, match="unexpected answer"):
        site.client().call("model.upsert", {})


def test_upload_file_in_parts(site, tmp_path):
    f = tmp_path / "x.safetensors"
    f.write_bytes(bytes(range(25)))
    seen = []
    out = site.client().upload_file(f, "hero.safetensors", progress=lambda done, total: seen.append((done, total)))
    assert out == {"url": "https://storage.example/p1", "backend": "b2"}
    assert site.parts == {"/p1": bytes(range(10)), "/p2": bytes(range(10, 20)), "/p3": bytes(range(20, 25))}
    assert site.body("/api/upload") == {"filename": "hero.safetensors", "type": "model", "size": 25}
    assert site.body("/api/upload/complete") == {
        "bucket": "b", "key": "k", "type": "model", "uploadId": "u", "backend": "b2",
        "parts": [{"ETag": f'"/p{i}"', "PartNumber": i} for i in (1, 2, 3)]}
    assert seen[-1] == (25, 25)
    for r in site.requests:
        if r.url.host == "storage.example":
            assert "authorization" not in r.headers and "transfer-encoding" not in r.headers


def test_a_part_is_tried_again(site, tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"0123456789abc")
    site.answers["/p2"] = [httpx.Response(500), httpx.ConnectError("reset"), None]
    site.client().upload_file(f, "x")
    assert site.parts["/p2"] == b"abc"


def test_a_failed_upload_is_aborted(site, tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"0123456789abc")
    site.answers["/p2"] = httpx.Response(403, text="<Error>sig=x</Error>")
    with pytest.raises(CivitaiError, match="part 2 of 2") as e:
        site.client().upload_file(f, "x")
    assert "sig" not in str(e.value) and site.calls()[-1] == "/api/upload/abort"


def test_a_stopped_upload_is_aborted(site, tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"0123456789abc")
    with pytest.raises(CivitaiError, match="cancelled"):
        site.client().upload_file(f, "x", stopped=lambda: "/p1" in site.parts)
    assert "/p2" not in site.parts and site.calls()[-1] == "/api/upload/abort"


def test_storage_must_be_https(site, tmp_path):
    f = tmp_path / "x.png"
    f.write_bytes(b"png")
    site.answers["/api/v1/image-upload"] = httpx.Response(200, json={"id": "a", "uploadURL": "http://storage.example/i"})
    with pytest.raises(CivitaiError, match="unexpected answer"):
        site.client().upload_image(f)


def test_upload_image(site, tmp_path):
    f = tmp_path / "01.png"
    f.write_bytes(b"png")
    assert site.client().upload_image(f) == "uuid-101"
    assert site.parts == {"/i101": b"png"} and site.body("/api/v1/image-upload") == {"filename": "01.png", "contentType": "image/png"}
    assert site.requests[-1].headers["content-type"] == "image/png" and "authorization" not in site.requests[-1].headers


def test_only_civitais_own_hosts():
    with pytest.raises(ValueError):
        CivitaiClient(KEY, "example.com")


def test_finishing_the_upload_is_tried_again_when_the_site_is_busy(site, tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"0123456789abc")
    site.answers["/api/upload/complete"] = [httpx.Response(503, text="busy"), None]
    assert site.client().upload_file(f, "x")["url"] and "/api/upload/abort" not in site.calls()


def test_a_refusal_by_a_firewall_does_not_blame_the_key(site):
    site.answers["/api/trpc/model.upsert"] = httpx.Response(403, text="<html>Just a moment</html>")
    with pytest.raises(CivitaiError) as e:
        site.client().call("model.upsert", {})
    assert "access" not in str(e.value)


def test_a_key_with_curly_quotes_is_named_as_the_problem():
    with pytest.raises(CivitaiError, match="copy it again") as e:
        CivitaiClient("\u201cabc\u201d", "civitai.com")
    assert "abc" not in str(e.value)
