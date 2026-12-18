"""The LoRA catalog's page: filters, corrections, previews, sorting."""
import json

import pytest
from fastapi.testclient import TestClient

from chargen.comfy import ComfyError
from chargen.lora_catalog import SORT_KEY, Correction, entry_id
from chargen.web.app import create_app
from chargen.worker import Worker
from tests.conftest import manage, png_bytes

HOOD, HAT, ODD = (entry_id(f) for f in ("hood.safetensors", "Anima/hat.safetensors", "odd.safetensors"))


@pytest.fixture
def worker():
    return Worker()  # not started: jobs stay pending


@pytest.fixture
def client(store, pipeline, worker, fake_comfy, tmp_path):
    root = tmp_path / "loras"
    (root / "Anima").mkdir(parents=True)
    for f in ("hood.png", "Anima/hat.mp4", "notes.txt"):
        (root / f).write_bytes(png_bytes((8, 8)))
    (tmp_path / "secret.png").write_bytes(b"x")
    fake_comfy.folders = {"loras": [str(root)]}
    fake_comfy.loras = ["hood.safetensors", "Anima\\hat.safetensors", "odd.safetensors"]
    fake_comfy.metadata = {"hood.safetensors": {"ss_tag_frequency": json.dumps({"a": {"red hood": 9}})}}

    pic = lambda p: f"{tmp_path.as_posix()}/{p}"
    manage(root, "hood.safetensors", model_name="Red <b>hood</b>", preview_url=pic("loras/hood.png"), preview_nsfw_level=8,
           civitai={"trainedWords": ["hood"]})
    manage(root, "Anima/hat.safetensors", model_name="Hats", base_model="Anima", preview_url=pic("loras/Anima/hat.mp4"))
    manage(root, "odd.safetensors", model_name="Odd one", base_model="Unknown", preview_url=pic("secret.png"))
    return TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))


def shown(client, **params):
    page = client.get("/designer/loras", params=params).text
    return [i for i, e in (("hood", HOOD), ("hat", HAT), ("odd", ODD)) if f'id="l-{e}"' in page]


def test_the_page_lists_the_library(client):
    page = client.get("/designer/loras").text
    assert "Red &lt;b&gt;hood&lt;/b&gt;" in page and "<b>hood" not in page
    assert shown(client) == ["hood", "hat", "odd"]
    assert page.count("<video") == 1 and 'class="lora-thumb nsfw"' in page  # blurred unless shown on purpose
    assert "not sorted yet" in page and "No data of LoRA Manager" not in page and 'class="callout warn"' not in page


def test_the_nav_leads_here(client):
    assert 'href="/designer"' in client.get("/").text
    assert 'href="/designer/loras"' in client.get("/designer").text


def test_filters(client, pipeline):
    assert shown(client, q="RED hood") == ["hood"] and shown(client, q="spaceship") == []
    assert shown(client, family="anima") == ["hat"] and shown(client, family="unknown") == ["odd"]
    pipeline.catalog.correct(HOOD, Correction(type="outfit", summary="A hood."))
    assert shown(client, type="outfit") == ["hood"] and shown(client, state="unsorted") == ["hat"]
    pipeline.catalog.correct(HAT, Correction(hidden=True))
    assert shown(client) == ["hood", "odd"] and shown(client, state="hidden") == ["hat"]


def test_pages(client, monkeypatch):
    monkeypatch.setattr("chargen.web.routes_catalog.PER_PAGE", 2)
    assert shown(client) == ["hood", "hat"] and shown(client, page=2) == ["odd"] and shown(client, page=99) == ["odd"]
    assert "page=2" in client.get("/designer/loras", params={"q": ""}).text


def test_corrections(client, pipeline):
    r = client.post(f"/designer/loras/{HOOD}", data={"type": "outfit", "summary": "A hood.", "trigger": "", "strength": "0.6",
                                                     "family": "", "back": "family=illustrious"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/designer/loras?family=illustrious#l-{HOOD}"
    e = pipeline.catalog.get(HOOD)
    assert (e.type, e.summary, e.strength, e.trigger) == ("outfit", "A hood.", 0.6, "hood")
    client.post(f"/designer/loras/{HOOD}", data={"hidden": "on"})
    assert pipeline.catalog.get(HOOD).hidden and pipeline.catalog.get(HOOD).strength == 0.8


@pytest.mark.parametrize("data", [{"type": "hat"}, {"strength": "lots"}, {"strength": "70"}, {"family": "pony"}])
def test_refused_corrections(client, pipeline, data):
    assert client.post(f"/designer/loras/{HOOD}", data=data).status_code == 400
    assert pipeline.catalog.get(HOOD).correction == Correction()


def test_unknown_entries(client):
    assert client.post("/designer/loras/nope", data={}).status_code == 404
    assert client.get("/designer/loras/nope/preview").status_code == 404


def test_previews_only_of_the_lora_folders(client):
    assert client.get(f"/designer/loras/{HOOD}/preview").headers["content-type"] == "image/png"
    assert client.get(f"/designer/loras/{HAT}/preview").headers["content-type"] == "video/mp4"
    assert client.get(f"/designer/loras/{ODD}/preview").status_code == 404  # outside of them


def test_previews_only_of_pictures(client, tmp_path):
    for path in ("loras/notes.txt", "loras/../secret.png"):
        manage(tmp_path / "loras", "hood.safetensors", preview_url=f"{tmp_path.as_posix()}/{path}")
        client.get("/designer/loras")  # reads the library again
        assert client.get(f"/designer/loras/{HOOD}/preview").status_code == 404


def test_a_replaced_preview_has_another_address(client, tmp_path):
    import os
    import re
    address = lambda: re.search(rf"/designer/loras/{HOOD}/preview\?v=\d+", client.get("/designer/loras").text)[0]
    before = address()
    os.utime(tmp_path / "loras" / "hood.png", (1, 1))
    assert address() != before and client.get(address()).status_code == 200


def test_favourites_first(client, tmp_path):
    manage(tmp_path / "loras", "odd.safetensors", model_name="Odd one", favorite=True)
    page = client.get("/designer/loras").text
    assert page.index(f'id="l-{ODD}"') < page.index(f'id="l-{HOOD}"')


def test_sorting_is_queued_in_portions_behind_everything_else(client, worker, monkeypatch):
    monkeypatch.setattr("chargen.web.routes_catalog.PORTION", 1)
    client.post("/designer/loras/sort")
    jobs = worker.jobs()
    assert [(j.project, j.late, j.offline) for j in jobs] == [(SORT_KEY, True, True)] * 2  # the odd one has no family
    client.post("/designer/loras/sort")  # pressed twice
    assert worker.pending() == 2
    page = client.get("/designer/loras").text
    assert "Sorting" in page and 'action="/designer/loras/sort"' not in page
    assert 'href="/designer/loras"' in client.get("/queue").text


def test_what_is_missing_is_said(client, fake_comfy, pipeline, monkeypatch, tmp_path):
    for f in (tmp_path / "loras").rglob("*.metadata.json"):
        f.unlink()
    assert "No data of LoRA Manager" in client.get("/designer/loras").text

    def down(*a):
        raise ComfyError("ComfyUI unreachable")
    monkeypatch.setattr(fake_comfy, "node_info", down)
    assert "ComfyUI unreachable" in client.get("/designer/loras").text
    (pipeline.store.root / "_loras").mkdir()
    (pipeline.store.root / "_loras" / "catalog.json").write_text("{", encoding="utf-8")
    r = client.get("/designer/loras")
    assert r.status_code == 200 and "is damaged" in r.text


def test_a_lora_that_is_never_offered_says_why(client, fake_comfy, pipeline):
    fake_comfy.metadata["hood.safetensors"] = {"ss_tag_frequency": json.dumps({"a": {"red hood": 9, "child": 1, "sex": 9}})}
    pipeline.__dict__.pop("_loras", None)
    assert "never offered" in client.get("/designer/loras").text and "child" in client.get("/designer/loras").text


# ---------- test images ----------
def tests_waiting(worker):
    return [(j.args[1], j.late, j.offline) for j in worker.jobs() if j.fn.__name__ == "test_lora"]


def test_test_one_the_selected_or_all(client, worker, pipeline):
    page = client.get("/designer/loras").text
    assert "Test all 2 without images here (4 images)" in page  # the odd one has no family
    r = client.post("/designer/loras/test", data={"ids": HOOD, "back": "family=illustrious"}, follow_redirects=False)
    assert r.headers["location"] == f"/designer/loras?family=illustrious#l-{HOOD}"
    assert tests_waiting(worker) == [(HOOD, True, False)]
    page = client.get("/designer/loras").text
    assert "Test images: 1 LoRA left" in page and "its test waits or runs" in page and "Test all 1 without" in page
    assert "Sorting:" not in page  # both are jobs of the catalog
    client.post("/designer/loras/test", data={"ids": [HOOD, HAT]})
    assert [i for i, *_ in tests_waiting(worker)] == [HOOD, HAT]  # not twice
    worker.cancel_all()
    client.post("/designer/loras/test", data={"every": "1", "family": "anima"})
    assert [i for i, *_ in tests_waiting(worker)] == [HAT]
    for data in ({}, {"ids": ODD}, {"every": "1", "q": "nothing"}):
        assert client.post("/designer/loras/test", data=data).status_code == 409


def test_the_images_on_the_page(client, worker, pipeline, monkeypatch, fake_comfy):
    fake_comfy.checkpoints = ["wai.safetensors"]
    reads = ["1girl, smile", "1girl, <b>cape</b>"]
    monkeypatch.setattr(pipeline, "_read_tags", lambda u: reads.pop(0))
    pipeline.designer.test_lora(SORT_KEY, HOOD)
    t = pipeline.catalog.get(HOOD).test
    page = client.get("/designer/loras").text
    assert f"/lora-tests/{t.image}" in page and f"/lora-tests/{t.plain}" in page and "adds: &lt;b&gt;cape&lt;/b&gt;" in page
    assert client.get(f"/lora-tests/{t.image}").status_code == 200
    for bad in ("tests.json", "..%2Ftests.json", "t0000000000.png"):
        assert client.get(f"/lora-tests/{bad}").status_code == 404
    assert shown(client, state="untested") == ["hat"]
    pipeline.catalog.correct(HOOD, Correction(strength=0.3))
    assert "test it again" in client.get("/designer/loras").text


def test_those_that_failed_come_last(client, worker, pipeline):
    pipeline.catalog.tests.fail("Anima\\hat.safetensors", "boom")
    assert "no test image: boom" in client.get("/designer/loras").text
    client.post("/designer/loras/test", data={"every": "1"})
    assert [i for i, *_ in tests_waiting(worker)] == [HOOD, HAT]


def test_stop_the_tests_and_a_stop_after_failures(client, worker, pipeline):
    client.post("/designer/loras/sort")
    client.post("/designer/loras/test", data={"every": "1"})
    page = client.get("/designer/loras").text
    assert "Stop the tests" in page
    client.post("/designer/loras/test/stop")
    assert tests_waiting(worker) == [] and worker.jobs()  # the sorting waits on
    pipeline.designer.tests_stopped = "3 tests in a row failed the same way, the others were not started: boom"
    assert "the others were not started: boom. Fix that" in client.get("/designer/loras").text
    client.post("/designer/loras/test", data={"ids": HOOD})
    assert pipeline.designer.tests_stopped is None


def test_a_running_test_counts(client, worker, pipeline, monkeypatch):
    job = worker.submit_late("x", pipeline.designer.test_lora, SORT_KEY, HOOD)
    worker.cancel(job.id)
    monkeypatch.setattr(worker, "current_job", job)
    client.post("/designer/loras/test", data={"ids": HOOD})
    assert tests_waiting(worker) == [] and "Test images: 1 LoRA left" in client.get("/designer/loras").text


def test_only_test_images_are_served(client, pipeline):
    d = pipeline.catalog.tests.dir
    d.mkdir(parents=True, exist_ok=True)
    for name in ("x.png", "t0123456789.png"):
        (d / name).write_bytes(png_bytes((8, 8)))
    assert client.get("/lora-tests/x.png").status_code == 404 and client.get("/lora-tests/t0123456789.png").status_code == 200


def test_tests_of_one_family_follow_each_other(client, worker, pipeline, fake_comfy, tmp_path):
    fake_comfy.loras.append("Anima\\hat2.safetensors")
    manage(tmp_path / "loras", "Anima/hat2.safetensors", model_name="Hats 2", base_model="Anima")
    pipeline.catalog.entries(fresh=True)
    client.post("/designer/loras/test", data={"ids": [entry_id("Anima\\hat2.safetensors"), HOOD, HAT]})
    waiting = [i for i, *_ in tests_waiting(worker)]
    assert set(waiting[:2]) == {entry_id("Anima\\hat2.safetensors"), HAT} and waiting[2] == HOOD


def test_the_blur_follows_what_is_known_now(client, pipeline, monkeypatch, tmp_path):
    from chargen.lora_tests import LoraTest
    pipeline.catalog.tests.keep("Anima\\hat.safetensors", LoraTest(image="t0123456789.png", plain="p0123456789ab.png"), [])
    blurred = lambda: 'class="lora-pair nsfw"' in client.get("/designer/loras", params={"family": "anima"}).text
    assert not blurred()
    manage(tmp_path / "loras", "Anima/hat.safetensors", model_name="Hats", base_model="Anima", civitai={"model": {"nsfw": True}})
    pipeline.catalog.entries(fresh=True)
    assert blurred()


def test_a_test_image_as_the_picture_is_blurred_as_the_lora_is_now(client, pipeline, tmp_path):
    from chargen.lora_tests import LoraTest
    manage(tmp_path / "loras", "odd.safetensors", model_name="Odd one", base_model="Unknown")  # no preview
    pipeline.catalog.entries(fresh=True)
    pipeline.catalog.tests.keep("odd.safetensors", LoraTest(image="t0123456789.png", plain="p0123456789ab.png"), [])
    thumb = lambda: client.get("/designer/loras", params={"state": "all"}).text.split(f'id="l-{ODD}"')[1].split("lora-card-body")[0]
    assert "/lora-tests/t0123456789.png" in thumb() and "nsfw" not in thumb()
    manage(tmp_path / "loras", "odd.safetensors", model_name="Odd one", base_model="Unknown", civitai={"model": {"nsfw": True}})
    pipeline.catalog.entries(fresh=True)
    assert "nsfw" in thumb()
