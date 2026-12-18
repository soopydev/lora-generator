"""The Dataset page (design 2026-12-09)."""
from tests.conftest import png_bytes
from tests.test_web import BIBLE_FORM, _create, _import, client  # noqa: F401  (fixture)


def test_dataset_page_shows_meter_items_and_references(client, store):
    _import(client, n=3)
    page = client.get("/p/ds/dataset").text
    assert "3 / 30 images" in page
    assert "back view" in page and "full body" in page  # one chip per rule
    assert page.count('class="ds-item') == 3 and "imported" in page
    assert 'name="ref" value="i001" checked' in page  # pre-selected reference


def test_dataset_page_for_an_illustration_project(client):
    _create(client)
    page = client.get("/p/hero/dataset").text
    assert "0 / 30 images" in page and 'action="/p/hero/dataset/import"' not in page  # no import form


def test_small_images_are_flagged_not_dropped(client, store):
    _import(client, n=1)  # 64 px images
    assert "too small for training" in client.get("/p/ds/dataset").text


def test_dataset_page_lists_the_last_uploads_skipped_files(client, store):
    files = [("image", ("a.png", png_bytes((64, 64)), "image/png")), ("image", ("x.txt", b"no", "text/plain"))]
    client.post("/projects", data={"name": "ds", "source": "import"}, files=files)
    assert "x.txt: not a readable image" in client.get("/p/ds/dataset").text


def test_remove_imported_deletes_it_and_generated_is_rejected(client, store):
    from chargen.dataset import set_references
    from tests.test_pipeline import _imported
    _import(client, n=3)
    store.update("ds", lambda p: set_references(p, ["i001"]))
    r = client.post("/p/ds/dataset/i003/remove", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/ds/dataset"
    p = store.load("ds")
    assert "i003" not in [s.id for s in p.shots] and not store.path("ds", "import/i003.png").exists()
    assert client.post("/p/ds/dataset/i001/remove").status_code == 409  # a reference: choose another first
    assert client.post("/p/ds/dataset/nope/remove").status_code == 404
    _create(client)
    store.update("hero", lambda p: p.shots.append(_imported("s001").model_copy(update={"imported": False})))
    client.post("/p/hero/dataset/s001/remove")
    assert store.load("hero").shot("s001").rejected


def test_choose_references(client, store):
    _import(client, n=3)
    client.post("/p/ds/dataset/references", data={"ref": ["i003", "i002"]})
    assert store.load("ds").input_images == ["import/i003.png", "import/i002.png"]
    assert client.post("/p/ds/dataset/references", data={}).status_code == 400
    _create(client)
    assert client.post("/p/hero/dataset/references", data={"ref": ["i001"]}).status_code == 400


def test_concept_import_references_stay_once_the_sheet_is_drawn(client, store):
    from chargen.models import Candidate
    _import(client, n=2, kind="outfit")
    store.update("ds", lambda p: p.panels[0].candidates.append(Candidate(id="c1", seed=1, status="done", path="x.png")))
    assert client.post("/p/ds/dataset/references", data={"ref": ["i002"]}).status_code == 409


def test_add_images_tags_them_and_lists_skipped(client, store):
    _import(client, n=1)
    files = [("image", ("new.png", png_bytes((64, 64), color=(50, 60, 70)), "image/png")),
             ("image", ("bad.txt", b"x", "text/plain"))]
    page = client.post("/p/ds/dataset/import", files=files).text
    assert "added 1 image" in page and "bad.txt: not a readable image" in page
    p = store.load("ds")
    assert len(p.shots) == 2 and p.shot("i002").candidate("import").tags  # tagged by the inline worker
    _create(client)
    assert client.post("/p/hero/dataset/import", files=files).status_code == 400


def test_read_again_retags_untagged_items(client, store, fake_comfy):
    fake_comfy.fail = True
    _import(client, n=1)
    assert not store.load("ds").shot("i001").candidate("import").tags
    assert "Read the images again" in client.get("/p/ds/dataset").text
    fake_comfy.fail = False
    client.post("/p/ds/dataset/retag")
    assert store.load("ds").shot("i001").candidate("import").tags


def test_top_up_from_the_page(client, store):
    from chargen.models import DatasetTarget
    _import(client, n=2)
    client.post("/p/ds/bible", data=BIBLE_FORM | {"action": "continue"})  # -> REVIEW
    store.update("ds", lambda p: setattr(p.options, "target", DatasetTarget(min_images=4, rules={})))  # 3 shots
    r = client.post("/p/ds/dataset/topup", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/ds/review"
    p = store.load("ds")
    generated = [s for s in p.shots if not s.imported]
    assert len(generated) == 3 and all(c.status == "done" for s in generated for c in s.candidates)
    assert "3 waiting for review" in client.get("/p/ds/dataset").text


def test_top_up_refusal_is_a_409(client, store):
    _create(client)  # illustration project, sheet not approved yet
    r = client.post("/p/hero/dataset/topup")
    assert r.status_code == 409 and "Top up refused: finish the bible first" in r.text  # the page, with why


def test_top_up_anyway_after_max_rounds(client, store):
    from chargen.models import DatasetTarget
    _import(client, n=1)
    store.update("ds", lambda p: (setattr(p.options, "target", DatasetTarget(min_images=5, rules={})),
                                  setattr(p, "topup_rounds", 3), setattr(p, "stage", "review")))
    page = client.get("/p/ds/dataset").text
    assert "Top up anyway" in page and 'name="force"' in page
    assert client.post("/p/ds/dataset/topup").status_code == 409
    assert client.post("/p/ds/dataset/topup", data={"force": "1"}).status_code == 200


def test_review_flags_a_generated_near_copy_of_an_imported_image(client, store):
    import shutil
    from chargen.models import Candidate, Shot
    _import(client, n=1)
    shutil.copy(store.path("ds", "import/i001.png"), store.path("ds", "shots/copy.png"))
    store.update("ds", lambda p: p.shots.append(Shot(
        id="s001", framing="full_body", angle="front", pose="standing", expression="smile", background="park",
        candidates=[Candidate(id="c1", seed=1, status="done", path="shots/copy.png")])))
    assert "near-copy of imported image i001" in client.get("/p/ds/review").text


def test_target_form_saves_and_resets_to_defaults(client, store):
    _import(client, n=1)
    client.post("/p/ds/dataset/target", data={"min_images": "12", "rule_back view": "2", "train_when_full": "on"})
    t = store.load("ds").options.target
    assert t.min_images == 12 and t.rules["back view"] == 2 and t.rules["full body"] == 5 and t.train_when_full
    assert client.post("/p/ds/dataset/target", data={"min_images": "0"}).status_code == 400
    assert client.post("/p/ds/dataset/target", data={"rule_wings": "2"}).status_code == 400
    client.post("/p/ds/dataset/target", data={"action": "defaults"})
    t = store.load("ds").options.target
    assert t.min_images is None and t.rules is None and not t.train_when_full


def test_a_change_that_fills_the_dataset_queues_the_training_once(client, store, pipeline, monkeypatch):
    from chargen.models import DatasetTarget
    calls = []
    monkeypatch.setattr(pipeline, "finish_dataset", lambda name: calls.append(name))
    _import(client, n=1)
    store.update("ds", lambda p: (setattr(p.options, "target",
                                           DatasetTarget(min_images=1, rules={}, train_when_full=True)),
                                  setattr(p, "stage", "review")))
    client.post("/p/ds/dataset/retag")  # any dataset change re-checks the meter
    client.post("/p/ds/dataset/retag")
    assert calls == ["ds"]  # once per fill


def test_approving_on_review_can_fill_the_dataset(client, store, pipeline, monkeypatch):
    from chargen.models import Candidate, DatasetTarget, Shot
    calls = []
    monkeypatch.setattr(pipeline, "finish_dataset", lambda name: calls.append(name))
    _import(client, n=1)
    store.update("ds", lambda p: (setattr(p.options, "target",
                                           DatasetTarget(min_images=2, rules={}, train_when_full=True)),
                                  setattr(p, "stage", "review"),
                                  p.shots.append(Shot(id="s001", framing="full_body", angle="front", pose="standing",
                                                      expression="smile", background="park", candidates=[
                                                          Candidate(id="c1", seed=1, status="done",
                                                                    path="import/i001.png")]))))
    client.post("/p/ds/review/s001/pick/c1")
    assert calls == ["ds"]


def test_train_button(client, store, pipeline, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "finish_dataset", lambda name: calls.append(name))
    _import(client, n=1)
    store.update("ds", lambda p: (setattr(p, "dataset_error", "old failure"), setattr(p, "stage", "review")))
    r = client.post("/p/ds/dataset/train", follow_redirects=False)
    assert r.headers["location"] == "/p/ds/dataset" and calls == ["ds"] and store.load("ds").dataset_error is None
    store.update("ds", lambda p: setattr(p.training, "status", "running"))
    assert client.post("/p/ds/dataset/train").status_code == 409


def test_bible_continue_trains_an_import_that_is_already_full(client, store, pipeline, monkeypatch):
    from chargen.models import DatasetTarget
    calls = []
    monkeypatch.setattr(pipeline, "finish_dataset", lambda name: calls.append(name))
    _import(client, n=1)
    store.update("ds", lambda p: setattr(p.options, "target",
                                         DatasetTarget(min_images=1, rules={}, train_when_full=True)))
    client.post("/p/ds/bible", data=BIBLE_FORM | {"action": "continue"})
    assert calls == ["ds"]


def _queue_client(store, pipeline, fake_comfy):
    from fastapi.testclient import TestClient
    from chargen.web.app import create_app
    from tests.test_web import QueueWorker
    worker = QueueWorker()
    return TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[])), worker


def test_train_twice_queues_one_job(store, pipeline, fake_comfy):
    c, worker = _queue_client(store, pipeline, fake_comfy)
    store.create_import("ds", "character", [("a.png", png_bytes((64, 64)))])
    store.update("ds", lambda p: setattr(p, "stage", "review"))
    assert c.post("/p/ds/dataset/train").status_code == 200
    assert c.post("/p/ds/dataset/train").status_code == 409
    assert [fn.__name__ for fn, _ in worker.jobs] == ["finish_dataset"]
    assert 'title="a dataset training is already queued"' in c.get("/p/ds/dataset").text


def test_train_waits_for_the_bible(client, store):
    _import(client, n=1)
    store.update("ds", lambda p: setattr(p, "stage", "bible"))
    assert client.post("/p/ds/dataset/train").status_code == 409


def test_added_images_that_fill_the_coverage_train_after_they_are_read(store, pipeline, fake_comfy, monkeypatch):
    from chargen.models import DatasetTarget
    c, worker = _queue_client(store, pipeline, fake_comfy)
    calls = []
    monkeypatch.setattr(pipeline, "finish_dataset", lambda name: calls.append(name))
    store.create_import("ds", "character", [("a.png", png_bytes((64, 64)))])
    store.update("ds", lambda p: (setattr(p, "stage", "review"), setattr(p.options, "target", DatasetTarget(
        min_images=2, rules={"full body": 1}, train_when_full=True))))
    fake_comfy.tags = "1girl, full body"  # what the tagger reads on the new image
    c.post("/p/ds/dataset/import", files=[("image", ("b.png", png_bytes((64, 64), color=(3, 3, 3)), "image/png"))])
    assert [fn.__name__ for fn, _ in worker.jobs] == ["tag_imports", "train_when_full"]
    worker.run_all()
    assert calls == ["ds"]


def test_remove_survives_a_file_in_use(client, store, monkeypatch):
    from pathlib import Path
    _import(client, n=3)
    from chargen.dataset import set_references
    store.update("ds", lambda p: set_references(p, ["i001"]))
    monkeypatch.setattr(Path, "unlink", lambda self, missing_ok=False: (_ for _ in ()).throw(PermissionError("busy")))
    r = client.post("/p/ds/dataset/i003/remove", follow_redirects=False)
    assert r.status_code == 303 and "i003" not in [s.id for s in store.load("ds").shots]


def test_back_to_defaults_ignores_the_other_fields(client, store):
    _import(client, n=1)
    r = client.post("/p/ds/dataset/target", data={"min_images": "x", "action": "defaults"}, follow_redirects=False)
    assert r.status_code == 303


def test_stepper_survives_an_unusual_stage(client, store):
    _import(client, n=1)
    store.update("ds", lambda p: setattr(p, "stage", "shotlist"))
    assert client.get("/p/ds/dataset").status_code == 200


class JobsWorker:
    """Like the real worker's queue: Job objects, which say their project."""
    current = None
    current_job = None

    def __init__(self):
        self.queued = []

    def submit(self, label, fn, *args):
        from chargen.worker import Job
        self.queued.append(Job(id=len(self.queued), label=label, fn=fn, args=args, project=args[0]))

    def jobs(self):
        return list(self.queued)

    def pending(self):
        return len(self.queued)


def test_dataset_page_polls_only_for_its_own_jobs(store, pipeline, fake_comfy):
    from fastapi.testclient import TestClient
    from chargen.web.app import create_app
    worker = JobsWorker()
    c = TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))
    store.create_import("ds", "character", [("a.png", png_bytes((64, 64)))])
    store.create_import("other", "character", [("a.png", png_bytes((64, 64)))])
    worker.submit("other: x", pipeline.tag_imports, "other")
    assert 'hx-get="/p/ds/dataset"' not in c.get("/p/ds/dataset").text
    worker.submit("ds: x", pipeline.tag_imports, "ds")
    assert 'hx-get="/p/ds/dataset"' in c.get("/p/ds/dataset").text
