"""The Scenes pages: list, create, edit (boxes, people, captions), render, retry, delete, files."""
import pytest
from fastapi.testclient import TestClient

from chargen.web.app import create_app
from chargen.worker import Worker
from tests.test_pipeline_scenes import cafe, _moss_project  # noqa: F401  (fixture)


class SceneWorker:
    """Runs jobs at once; records cancels."""
    current = current_job = last_error = None

    def __init__(self):
        self.cancelled, self.labels = [], []

    def submit(self, label, fn, *args):
        self.labels.append(label)
        fn(*args)

    def pending(self):
        return 0

    def jobs(self):
        return []

    def running_job(self):
        return None

    def cancel_project(self, name):
        self.cancelled.append(name)
        return 0


@pytest.fixture
def worker():
    return SceneWorker()


@pytest.fixture
def client(store, pipeline, fake_comfy, worker):
    return TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))


def _form(s, **extra):
    """The editor's fields for scene s as they are, plus extra."""
    data = {"prompt": s.prompt, "negative": s.negative, "size": f"{s.width}x{s.height}", "model": s.model,
            "seed": str(s.seed), "count": str(s.count), "rating": s.rating, "preset": s.preset}
    for i, slot in enumerate(s.slots):
        b = slot.box
        data[f"slot{i}_box"] = f"{b.x0},{b.y0},{b.x1},{b.y1}"
        data[f"slot{i}_caption"] = slot.caption
        for k, sl in enumerate(slot.loras):
            data[f"slot{i}_project{k}"] = sl.project
            data[f"slot{i}_strength{k}"] = "" if sl.strength is None else str(sl.strength)
    for i, ob in enumerate(s.objects):
        b = ob.box
        data[f"obj{i}_box"] = f"{b.x0},{b.y0},{b.x1},{b.y1}"
        data[f"obj{i}_caption"] = ob.caption
    return data | extra


def test_create_a_scene(client, pipeline):
    page = client.get("/scenes").text
    assert "New scene" in page and "No project has a MOSS-Image LoRA ready" in page
    r = client.post("/scenes", data={"name": "park", "preset": "row3"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/scenes/park"
    s = pipeline.scenes.load("park")
    assert len(s.slots) == 3 and s.preset == "row3"
    assert client.post("/scenes", data={"name": "PARK", "preset": "side"}).status_code == 409
    assert client.post("/scenes", data={"name": "../x", "preset": "side"}).status_code == 400
    assert client.post("/scenes", data={"name": "y", "preset": "nope"}).status_code == 400
    assert ">park<" in client.get("/scenes").text


def test_the_editor_lists_ready_projects_only(client, store, pipeline, cafe):
    _moss_project(store, "Untrained", "untrchr", "r9")  # a LoRA but no chosen epoch
    page = client.get("/scenes/cafe").text
    assert page.count('class="scene-box person"') == 2 and page.count('class="scene-box object"') == 1
    assert 'data-input="slot0_box"' in page and 'data-input="obj0_box"' in page
    assert '<option value="Rika" selected>' in page and '<option value="Untrained"' not in page
    store.update("Rika", lambda p: setattr(p, "lora", None))
    page = client.get("/scenes/cafe").text
    assert "Rika (not ready)" in page and "person 1 (Rika): no epoch chosen" in page


def test_save_people_captions_and_boxes(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/cafe", data=_form(s, slot1_project0="Rika", slot1_strength0="0.6",
                                                 slot1_caption="  rikachr   waves ", slot0_box="0,0,600,896",
                                                 prompt="a park", action="save"), follow_redirects=False)
    assert r.status_code == 303
    s = pipeline.scenes.load(cafe)
    assert s.slots[1].loras[0].project == "Rika" and s.slots[1].loras[0].strength == 0.6
    assert s.slots[1].caption == "rikachr waves" and s.slots[0].box.x1 == 600 and s.prompt == "a park"


def test_a_box_inside_another_is_not_saved(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/cafe", data=_form(s, slot0_box="0,0,1344,896", action="save"))
    assert r.status_code == 400 and "contains" in r.text and "Not saved" in r.text
    assert pipeline.scenes.load(cafe).slots[0].box == s.slots[0].box


def test_bad_fields_are_named(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    for extra, word in (({"slot0_box": "a,b"}, "person 1"), ({"size": "5x5"}, "size"),
                        ({"count": "99"}, "count"), ({"slot0_strength0": "x"}, "slot0_strength0")):
        r = client.post("/scenes/cafe", data=_form(s, action="save", **extra))
        assert r.status_code == 400 and word in r.text, extra


def test_changing_the_size_rescales_the_boxes(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    client.post("/scenes/cafe", data=_form(s, size="896x1344", action="save"))
    t = pipeline.scenes.load(cafe)
    assert (t.width, t.height) == (896, 1344)
    assert t.slots[0].box.x1 == round(s.slots[0].box.x1 * 896 / 1344)
    assert t.slots[0].box.y1 == round(s.slots[0].box.y1 * 1344 / 896)


def test_preset_and_objects(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    client.post("/scenes/cafe", data=_form(s, preset="row3", action="preset"))
    t = pipeline.scenes.load(cafe)
    assert len(t.slots) == 3 and t.slots[0].loras[0].project == "Rika" and t.objects == []
    client.post("/scenes/cafe", data=_form(t, action="add_object"))
    t = pipeline.scenes.load(cafe)
    assert [o.caption for o in t.objects] == ["an object"]
    client.post("/scenes/cafe", data=_form(t, obj0_caption="a bench", action="save"))
    assert pipeline.scenes.load(cafe).objects[0].caption == "a bench"
    client.post("/scenes/cafe", data=_form(pipeline.scenes.load(cafe), action="remove_object:0"))
    assert pipeline.scenes.load(cafe).objects == []


def test_render_lists_the_images(client, pipeline, worker, fake_comfy, cafe):
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/cafe", data=_form(s, action="render"), follow_redirects=False)
    assert r.status_code == 303 and len(worker.labels) == 2 and worker.labels[0].startswith("scene:cafe: image ")
    s = pipeline.scenes.load(cafe)
    assert all(i.status == "done" for i in s.images)
    page = client.get("/scenes/cafe").text
    url = f"/scene-files/cafe/{s.images[0].path}"
    assert url in page and client.get(url).status_code == 200
    assert f"/scene-files/cafe/{sorted(s.images, key=lambda i: i.seed)[0].path}" in client.get("/scenes").text


def test_render_problems_show_on_the_page(client, store, pipeline, cafe):
    store.update("Natsume", lambda p: setattr(p, "lora", None))
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/cafe", data=_form(s, action="render"))
    assert r.status_code == 200 and "person 2 (Natsume): no epoch chosen" in r.text


def test_adults_only_render_is_a_conflict(client, store, pipeline, cafe):
    store.update("Rika", lambda p: setattr(p, "rating", "nsfw"))
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/cafe", data=_form(s, slot1_caption="a schoolgirl", action="render"))
    assert r.status_code == 409 and "schoolgirl" in r.text


def test_retry_a_failed_image(client, pipeline, worker, fake_comfy, cafe):
    ids = pipeline.queue_scene(cafe)
    pipeline.scenes.update(cafe, lambda s: [setattr(i, "status", "failed") for i in s.images])
    client.post(f"/scenes/cafe/images/{ids[0]}/retry")
    assert pipeline.scenes.load(cafe).image(ids[0]).status == "done" and len(worker.labels) == 1


def test_scene_files_stay_inside_the_scene(client, pipeline, cafe):
    for url in ("/scene-files/cafe/..%2Fcafe.json", "/scene-files/cafe/x.json", "/scene-files/..%2Fx/i1.png",
                "/scene-files/cafe/missing.png"):
        assert client.get(url).status_code == 404, url


def test_delete_a_scene(client, pipeline, worker, cafe):
    pipeline.scenes.image_dir(cafe).mkdir(parents=True)
    assert client.post("/scenes/cafe/delete", data={"confirm": "nope"}).status_code == 400
    r = client.post("/scenes/cafe/delete", data={"confirm": "cafe"}, follow_redirects=False)
    assert r.status_code == 303 and worker.cancelled == ["scene:cafe"]
    assert pipeline.scenes.names() == [] and not pipeline.scenes.image_dir("cafe").exists()
    assert client.get("/scenes/cafe").status_code == 404


def test_deleting_a_project_cancels_scenes_that_use_it(client, worker, cafe):
    page = client.get("/p/Rika/delete").text
    assert "Scenes using its LoRA: cafe" in page
    client.post("/p/Rika/delete", data={"confirm": "Rika"})
    assert worker.cancelled == ["Rika", "scene:cafe"]


def test_header_links_to_scenes(client):
    assert 'href="/scenes"' in client.get("/").text


def test_queue_links_scene_jobs_to_the_scene(store, pipeline, fake_comfy):
    w = Worker(cleanup=pipeline.cancelled, stop=lambda job: None)
    c = TestClient(create_app(store, pipeline, w, fake_comfy, problems=[]))
    w.submit("scene:cafe: image i1", print, "scene:cafe", "i1")
    page = c.get("/queue/list").text
    assert 'href="/scenes/cafe"' in page and ">image i1<" in page


# ---------- review fixes ----------
def test_a_refused_size_change_is_not_scaled_twice(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    bad = _form(s, size="896x1344", slot0_box="0,0,1344,896", action="save")  # drawn at 1344x896, contains box 2
    r = client.post("/scenes/cafe", data=bad)
    assert r.status_code == 400 and 'name="box_size" value="896x1344"' in r.text
    shown = {k: v for k, v in bad.items()}
    shown["box_size"] = "896x1344"  # the refused page shows the boxes at the new size: post them as they are
    shown["slot0_box"] = "0,0,400,1300"
    shown["slot1_box"] = "448,0,896,1300"
    r = client.post("/scenes/cafe", data=shown, follow_redirects=False)
    assert r.status_code == 303
    t = pipeline.scenes.load(cafe)
    assert (t.width, t.height) == (896, 1344) and t.slots[1].box.y1 == 1300


def test_enter_in_a_field_saves(client, cafe):
    page = client.get("/scenes/cafe").text
    first = page.index('name="action"')
    assert page[first:first + 40].startswith('name="action" value="save"')


def test_unknown_action_and_too_many_objects(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    assert client.post("/scenes/cafe", data=_form(s, action="explode")).status_code == 400
    for _ in range(3):
        client.post("/scenes/cafe", data=_form(pipeline.scenes.load(cafe), action="add_object"))
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/cafe", data=_form(s, action="add_object"))
    assert r.status_code == 400 and "at most 4 objects" in r.text and len(pipeline.scenes.load(cafe).objects) == 4


def test_field_errors_name_the_field(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/cafe", data=_form(s, slot0_strength0="5", action="save"))
    assert r.status_code == 400 and "person 1&#39;s strength" in r.text
    r = client.post("/scenes/cafe", data=_form(s, slot0_box="0,0,inf,5", action="save"))
    assert r.status_code == 400 and "person 1&#39;s box" in r.text


def test_box_errors_are_refused_for_every_action_but_preset(client, pipeline, cafe):
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/cafe", data=_form(s, slot0_box="0,0,1344,896", action="add_object"))
    assert r.status_code == 400 and pipeline.scenes.load(cafe).objects == s.objects


def test_a_scene_deleted_during_a_post_is_a_404(client, pipeline, cafe, monkeypatch):
    s = pipeline.scenes.load(cafe)

    def gone(name, fn):
        raise FileNotFoundError(name)
    monkeypatch.setattr(pipeline.scenes, "update", gone)
    assert client.post("/scenes/cafe", data=_form(s, action="save")).status_code == 404


def test_the_url_case_does_not_split_jobs(client, pipeline, worker, cafe):
    probe = pipeline.scenes.file("cafe")
    if not probe.with_name("CAFE.json").exists():
        pytest.skip("case-sensitive file system")
    s = pipeline.scenes.load(cafe)
    r = client.post("/scenes/CAFE", data=_form(s, action="render"), follow_redirects=False)
    assert r.headers["location"] == "/scenes/cafe" and all(l.startswith("scene:cafe: ") for l in worker.labels)


def test_deleting_waits_for_the_running_scene_image(client, pipeline, worker, cafe, monkeypatch):
    import chargen.web.routes_scenes as rs
    from types import SimpleNamespace
    monkeypatch.setattr(rs, "STOP_WAIT", 0.2)
    worker.running_job = lambda: SimpleNamespace(project="scene:cafe")
    r = client.post("/scenes/cafe/delete", data={"confirm": "cafe"})
    assert r.status_code == 409 and pipeline.scenes.names() == ["cafe"]


def test_an_unreadable_scene_can_be_deleted(client, pipeline, cafe):
    pipeline.scenes.file("broken").write_text("{not json")
    page = client.get("/scenes").text
    assert "could not be read" in page and 'action="/scenes/broken/delete"' in page
    assert client.get("/scenes/broken").status_code == 404
    r = client.post("/scenes/broken/delete", data={"confirm": "broken"}, follow_redirects=False)
    assert r.status_code == 303 and pipeline.scenes.names() == ["cafe"]


def test_the_poll_skips_the_project_list(client, pipeline, cafe):
    pipeline.queue_scene(cafe)
    page = client.get("/scenes/cafe").text
    assert 'hx-trigger="every 3s"' in page and "Rika (character" in page
    poll = client.get("/scenes/cafe", headers={"HX-Request": "true"}).text
    assert "Rika (character" not in poll and 'id="live"' in poll
