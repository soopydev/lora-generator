"""Deleting a project from the UI."""
import pytest
from fastapi.testclient import TestClient

from chargen.web.app import create_app
from chargen.worker import Job, Worker
from tests.conftest import png_bytes


@pytest.fixture
def setup(store, pipeline, fake_comfy, tmp_path):
    w = Worker(cleanup=pipeline.cancelled)  # never started: jobs stay pending
    fake_comfy.folders = {"loras": [str(tmp_path / "loras")]}
    store.create("hero", "h.png", png_bytes((64, 64)))
    return w, TestClient(create_app(store, pipeline, w, fake_comfy, problems=[]))


def test_confirm_page_lists_what_goes(setup, store):
    w, client = setup
    (store.dir("hero") / "shots" / "s1.png").write_bytes(b"x")
    w.submit("hero: shot s1", print, "hero", "s1", "c1")
    page = client.get("/p/hero/delete").text
    assert 'action="/p/hero/delete"' in page and 'name="confirm"' in page
    assert "1 queued job" in page
    assert client.get("/p/nope/delete").status_code == 404
    assert 'href="/p/hero/delete"' in client.get("/p/hero/bible").text


def test_wrong_name_is_refused(setup, store):
    w, client = setup
    assert client.post("/p/hero/delete", data={"confirm": "her"}).status_code == 400
    assert store.names() == ["hero"]


def test_delete_cancels_jobs_and_removes_folder_and_lora_links(setup, store, pipeline, tmp_path):
    w, client = setup
    (cid,) = pipeline.queue_candidates("hero", ("panel", "front"), 1)
    w.submit("hero: panel front", pipeline.render_panel, "hero", "front", cid)  # its cleanup runs on a live project
    w.submit("hero: analyze", pipeline.analyze, "hero")
    w.submit("other: analyze", print, "other")
    links = tmp_path / "loras" / "chargen" / "hero" / "r1"
    links.mkdir(parents=True)
    r = client.post("/p/hero/delete", data={"confirm": "hero"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert store.names() == [] and not store.dir("hero").exists() and not links.parent.exists()
    assert [j.project for j in w.jobs()] == ["other"]


def test_a_running_job_that_does_not_stop_blocks_the_delete(setup, store, monkeypatch):
    w, client = setup
    monkeypatch.setattr("chargen.web.routes_delete.STOP_WAIT", 0.05)
    w.current_job, w._started = Job(id=9, label="hero: train", fn=print, args=("hero",), project="hero"), True
    r = client.post("/p/hero/delete", data={"confirm": "hero"})
    assert r.status_code == 409 and "still stopping" in r.text
    assert store.names() == ["hero"]


def test_unreadable_project_can_be_deleted(setup, store):
    w, client = setup
    (store.dir("hero") / "project.json").write_text("{broken", encoding="utf-8")
    assert 'href="/p/hero/delete"' in client.get("/").text
    assert "could not be read" in client.get("/p/hero/delete").text
    client.post("/p/hero/delete", data={"confirm": "hero"})
    assert not store.dir("hero").exists()


def test_cast_users_are_warned(setup, store):
    from chargen.models import CastSlot
    w, client = setup
    store.create_concept("duo", "action", [("r.png", png_bytes((64, 64)))])

    def cast(p):
        p.bible.people = 2
        p.bible.slots = [CastSlot(character="hero", trigger="herochr")]
    store.update("duo", cast)
    page = client.get("/p/hero/delete").text
    assert "duo" in page and "cast" in page


def test_a_cleanup_after_the_delete_is_harmless(setup, store, pipeline):
    """A job of the deleted project still waiting for ComfyUI is cleaned up by the worker after the folder is gone."""
    w, client = setup
    (cid,) = pipeline.queue_candidates("hero", ("panel", "front"), 1)
    job = w.submit("hero: panel front", pipeline.render_panel, "hero", "front", cid)
    store.delete("hero")
    pipeline.cancelled(job)  # what the worker's cleanup does
    assert not store.dir("hero").exists() and store.names() == []


def _scene_using(pipeline, scene, project):
    from chargen.scenes import Box, Scene, SceneLora, SceneSlot
    box = Box(x0=0, y0=0, x1=400, y1=800)
    pipeline.scenes.save(Scene(name=scene, slots=[SceneSlot(loras=[SceneLora(project=project)], box=box),
                                                   SceneSlot(loras=[SceneLora(project="other")], box=box)]))


def test_scene_users_are_listed_and_their_jobs_cancelled(setup, store, pipeline):
    w, client = setup
    _scene_using(pipeline, "cafe", "HERO")  # names are case-insensitive
    _scene_using(pipeline, "park", "other")
    w.submit("scene cafe: image", print, "scene:cafe")
    w.submit("scene park: image", print, "scene:park")
    page = client.get("/p/hero/delete").text
    assert "Scenes using its LoRA: cafe." in page and "park" not in page.split("Scenes using")[1].split("</div>")[0]
    assert "1 queued job" in page  # the scene's image counts as one of this project's jobs
    r = client.post("/p/hero/delete", data={"confirm": "hero"}, follow_redirects=False)
    assert r.status_code == 303 and store.names() == []
    assert [j.project for j in w.jobs()] == ["scene:park"]
    assert pipeline.scenes.names() == ["cafe", "park"]  # scenes stay; the editor shows the person as not ready


def test_design_users_are_listed_and_their_jobs_cancelled(setup, store, pipeline):
    from chargen.designs import Design, DesignLora
    w, client = setup
    for name, file in (("mira", "project:HERO"), ("nova", "hero.safetensors")):
        pipeline.designer.store.save(Design(name=name, loras=[DesignLora(file=file, family="anima")]))
        w.submit(f"design:{name}: image i1", print, f"design:{name}")
    page = client.get("/p/hero/delete").text
    assert "Character designs using its LoRA: mira." in page and "1 queued job" in page
    assert client.post("/p/hero/delete", data={"confirm": "hero"}, follow_redirects=False).status_code == 303
    assert [j.project for j in w.jobs()] == ["design:nova"] and pipeline.designer.store.names() == ["mira", "nova"]


def test_a_running_scene_image_that_does_not_stop_blocks_the_delete(setup, store, pipeline, monkeypatch):
    w, client = setup
    _scene_using(pipeline, "cafe", "hero")
    monkeypatch.setattr("chargen.web.routes_delete.STOP_WAIT", 0.05)
    w.current_job, w._started = Job(id=9, label="scene cafe", fn=print, args=(), project="scene:cafe"), True
    r = client.post("/p/hero/delete", data={"confirm": "hero"})
    assert r.status_code == 409 and "still stopping" in r.text
    assert store.names() == ["hero"]


def test_an_upload_is_cancelled_and_waited_for(store, pipeline, fake_comfy, monkeypatch):
    """Uploads to Civitai have their own worker."""
    uploads = Worker(cleanup=pipeline.cancelled)
    client = TestClient(create_app(store, pipeline, Worker(), fake_comfy, problems=[], uploads=uploads))
    store.create("hero", "h.png", png_bytes((64, 64)))
    monkeypatch.setattr("chargen.web.routes_delete.STOP_WAIT", 0.05)
    uploads.current_job, uploads._started = Job(id=1, label="u", fn=print, args=("hero",), project="hero"), True
    assert client.post("/p/hero/delete", data={"confirm": "hero"}).status_code == 409
    uploads.current_job, uploads._started = None, False
    uploads.submit("hero: draft on Civitai", pipeline.upload_civitai, "hero")
    assert "1 queued job" in client.get("/p/hero/delete").text
    client.post("/p/hero/delete", data={"confirm": "hero"})
    assert uploads.jobs() == [] and store.names() == []


def test_the_tests_of_its_lora_go_with_it(setup, store, pipeline):
    from chargen.lora_catalog import SORT_KEY, entry_id
    from chargen.lora_tests import LoraTest
    w, client = setup
    pipeline.catalog.tests.keep("project:hero", LoraTest(image="t0123456789.png", plain="p0123456789ab.png"), [])
    pipeline.catalog.tests.keep("other.safetensors", LoraTest(image="t9876543210.png", plain="p0123456789ab.png"), [])
    w.submit_late("test hero", pipeline.designer.test_lora, SORT_KEY, entry_id("project:hero"))
    w.submit_late("test other", pipeline.designer.test_lora, SORT_KEY, entry_id("other.safetensors"))
    client.post("/p/HERO/delete", data={"confirm": "HERO"})
    assert set(pipeline.catalog.tests.saved().tests) == {"other.safetensors"}
    assert [j.label for j in w.jobs()] == ["test other"]
