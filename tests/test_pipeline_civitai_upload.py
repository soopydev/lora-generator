"""Pipeline.queue_civitai / upload_civitai: a draft on Civitai, step by step, against the fake site."""
import json

import httpx
import pytest

from chargen import civitai
from chargen.models import CivitaiFields
from chargen.pipeline import PipelineError
from tests.test_civitai_api import FakeSite
from tests.test_pipeline_civitai import hero  # noqa: F401  (fixture)

TRPC = ["/api/trpc/model.upsert", "/api/trpc/modelVersion.upsert", "/api/trpc/modelFile.create",
        "/api/trpc/post.createWithImages"]


@pytest.fixture
def site(pipeline, monkeypatch):
    site = FakeSite(chunk=1000)
    site.hosts = []

    def client(key, host):
        assert key == "k"
        site.hosts.append(host)
        return site.client(host)
    monkeypatch.setenv("CIVITAI_API_KEY", "k")
    monkeypatch.setattr(pipeline, "civitai_client", client)
    return site


def upload(pipeline, name="hero", mode="continue"):
    pipeline.queue_civitai(name, mode)
    pipeline.upload_civitai(name)


def trpc(site):
    return [c for c in site.calls() if c.startswith("/api/trpc/")]


def sent(site, procedure):
    return site.body(f"/api/trpc/{procedure}")["json"]


def test_the_whole_draft(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    upload(pipeline)
    assert trpc(site) == TRPC
    model, version = sent(site, "model.upsert"), sent(site, "modelVersion.upsert")
    assert model["name"] == "hero" and model["type"] == "LORA" and model["status"] == "Draft" and model["nsfw"] is False
    assert model["description"].startswith("<p>") and {"name": "character"} in model["tagsOnModels"]
    u = store.load(hero).civitai.upload
    assert version["modelId"] == u.model_id and version["baseModel"] == "Anima" and version["status"] == "Draft"
    assert version["trainedWords"] == ["herochr"] and version["settings"] == {"strength": 0.9} and version["epochs"] == 2
    f = sent(site, "modelFile.create")
    assert f["modelVersionId"] == u.version_id and f["name"] == "herochr.safetensors" and f["type"] == "Model"
    assert f["url"] == "https://storage.example/p1" and f["metadata"] == {"format": "SafeTensor"} and f["backend"] == "b2"
    post = sent(site, "post.createWithImages")
    assert post["publish"] is False and post["modelVersionId"] == u.version_id and len(post["images"]) == 2
    first = post["images"][0]
    assert first["index"] == 0 and (first["width"], first["height"]) == (16, 24) and first["type"] == "image"
    assert first["meta"]["prompt"] == "1girl, herochr, smile" and first["meta"]["seed"] == 7 and first["meta"]["steps"] == 30
    assert first["meta"]["resources"][0]["name"] == "herochr" and first["meta"]["resources"][0]["weight"] == 0.9
    assert u.status == "done" and u.error is None and civitai.draft_url(u) == f"https://civitai.com/models/{u.model_id}/wizard"


def test_nothing_is_ever_published(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    upload(pipeline)
    for r in site.requests:
        assert "publish" not in r.url.path.lower()
        if r.url.host != "storage.example":
            text = r.content.decode()
            assert '"publish":true' not in text.replace(" ", "") and "Published" not in text and "publishedAt" not in text


@pytest.mark.parametrize("change, host", [
    (lambda p: None, "civitai.com"),
    (lambda p: setattr(p, "rating", "sensitive"), "civitai.red"),
    (lambda p: setattr(p, "rating", "nsfw"), "civitai.red"),
    (lambda p: setattr(p, "rating", "explicit"), "civitai.red"),
    (lambda p: setattr(p.lora, "rating", "sensitive"), "civitai.red"),  # trained so, the rating was lowered later
    (lambda p: setattr(p.grid.cells[0], "text", "masterpiece, sensitive, 1girl, herochr"), "civitai.red"),
    (lambda p: setattr(p.civitai, "fields", CivitaiFields(name="H", version="1", mature=True)), "civitai.red"),
])
def test_sensitive_and_higher_go_to_red(pipeline, store, hero, site, change, host):
    store.update(hero, change)
    pipeline.prepare_civitai(hero)
    upload(pipeline)
    u = store.load(hero).civitai.upload
    assert u.host == host and set(site.hosts) == {host} and civitai.draft_url(u).startswith(f"https://{host}/")
    assert {r.url.host for r in site.requests} == {host, "storage.example"}


@pytest.mark.parametrize("path", [*TRPC, "/api/upload", "/api/upload/complete", "/api/v1/image-upload"])
def test_a_failure_is_continued_without_repeating_a_finished_step(pipeline, store, hero, site, path):
    pipeline.prepare_civitai(hero)
    site.answers[path] = httpx.Response(400, json={"error": {"json": {"message": "not today"}}})
    upload(pipeline)
    u = store.load(hero).civitai.upload
    assert u.status == "failed" and "not today" in u.error
    del site.answers[path]
    upload(pipeline)
    assert store.load(hero).civitai.upload.status == "done"
    done = trpc(site)
    if path in done:
        done.remove(path)  # the refused one
    assert done == TRPC


def test_texts_changed_after_the_model_was_created_are_not_sent_again(pipeline, store, hero, site):
    """The user may have edited the draft on Civitai, or even published it."""
    pipeline.prepare_civitai(hero)
    site.answers["/api/upload"] = httpx.Response(500)
    upload(pipeline)
    store.update(hero, lambda p: setattr(p.civitai, "fields", CivitaiFields(name="New", version="v1")))
    pipeline.prepare_civitai(hero)
    del site.answers["/api/upload"]
    upload(pipeline)
    assert store.load(hero).civitai.upload.status == "done" and trpc(site) == TRPC


def test_another_epoch_needs_a_new_version(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    site.answers["/api/trpc/post.createWithImages"] = httpx.Response(500)
    upload(pipeline)
    (store.dir(hero) / "lora" / "herochr_comfy.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}other")
    store.update(hero, lambda p: setattr(p.lora, "epoch", "final"))
    pipeline.prepare_civitai(hero)
    with pytest.raises(PipelineError, match="another training or epoch"):
        pipeline.queue_civitai(hero, "continue")


def test_a_new_version_leaves_the_model_alone(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    upload(pipeline)
    first = store.load(hero).civitai.upload
    with pytest.raises(PipelineError, match="already uploaded"):
        pipeline.queue_civitai(hero, "continue")
    site.requests.clear()
    upload(pipeline, mode="version")
    u = store.load(hero).civitai.upload
    assert trpc(site) == TRPC[1:] and u.model_id == first.model_id and u.version_id != first.version_id
    assert civitai.draft_url(u) == f"https://civitai.com/models/{u.model_id}/model-versions/{u.version_id}/wizard"


def test_a_new_model_starts_over(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    upload(pipeline)
    first = store.load(hero).civitai.upload
    upload(pipeline, mode="new")
    assert store.load(hero).civitai.upload.model_id != first.model_id and trpc(site) == TRPC * 2


def test_a_draft_on_com_is_not_continued_once_it_belongs_on_red(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    site.answers["/api/upload"] = httpx.Response(500)
    upload(pipeline)
    store.update(hero, lambda p: setattr(p, "rating", "explicit"))
    pipeline.prepare_civitai(hero)
    for mode in ("continue", "version"):
        with pytest.raises(PipelineError, match="civitai.red"):
            pipeline.queue_civitai(hero, mode)
    upload(pipeline, mode="new")
    assert store.load(hero).civitai.upload.host == "civitai.red"


@pytest.mark.parametrize("change, message", [
    (lambda p: setattr(p.civitai, "prepared", ""), "prepare the files"),
    (lambda p: setattr(p.civitai, "fields", CivitaiFields(name="Other", version="v1")), "prepare the files"),
    (lambda p: setattr(p.lora, "run_id", "r0"), "older training"),
    (lambda p: setattr(p.civitai.upload, "status", "running"), "already"),
])
def test_refused_uploads_are_not_queued(pipeline, store, hero, site, change, message):
    pipeline.prepare_civitai(hero)
    store.update(hero, change)
    with pytest.raises(PipelineError, match=message):
        pipeline.queue_civitai(hero, "continue")
    assert store.load(hero).civitai.upload.status != "queued"


def test_an_image_and_a_key_are_needed(pipeline, store, hero, site, monkeypatch):
    store.update(hero, lambda p: setattr(p.civitai, "images", []))
    pipeline.prepare_civitai(hero)
    with pytest.raises(PipelineError, match="image"):
        pipeline.queue_civitai(hero, "continue")
    store.update(hero, lambda p: setattr(p.civitai, "images", None))
    pipeline.prepare_civitai(hero)
    monkeypatch.delenv("CIVITAI_API_KEY")
    with pytest.raises(PipelineError, match="CIVITAI_API_KEY"):
        pipeline.queue_civitai(hero, "continue")


def test_a_project_blocked_while_it_waited_is_not_sent(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    pipeline.queue_civitai(hero, "continue")

    def apply(p):
        p.rating, p.bible.trigger = "explicit", "herochr"
        p.civitai.fields = CivitaiFields(name="loli", version="v1")
    store.update(hero, apply)
    pipeline.upload_civitai(hero)
    u = store.load(hero).civitai.upload
    assert u.status == "failed" and "adults only" in u.error and site.requests == []


def test_files_changed_by_hand_are_not_sent(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    pipeline.queue_civitai(hero, "continue")
    (store.dir(hero) / "civitai" / "02.png").unlink()
    with pytest.raises(PipelineError, match="being uploaded"):  # not while the upload may be reading them
        pipeline.prepare_civitai(hero)
    pipeline.upload_civitai(hero)
    with pytest.raises(PipelineError, match="prepare them again"):
        pipeline.queue_civitai(hero, "continue")
    assert "prepare" in store.load(hero).civitai.upload.error and site.requests == []


def test_cancel_while_running_and_continue(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    real = site.__call__
    seen = []

    class Job:
        fn, args, project = pipeline.upload_civitai, (hero,), hero

    def stop_during(request):
        if request.url.path == "/api/upload" and not seen:
            seen.append(1)
            pipeline.stop_upload(Job)
        return real(request)
    site.client = lambda host: __import__("chargen.civitai_api", fromlist=["x"]).CivitaiClient(
        "k", host, http=httpx.Client(transport=httpx.MockTransport(stop_during)), pause=0)
    upload(pipeline)
    assert store.load(hero).civitai.upload.status == "cancelled" and site.parts == {}
    pipeline.resume_uploads()
    upload(pipeline)
    assert store.load(hero).civitai.upload.status == "done"


def test_cancelled_in_the_queue_and_restart(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    pipeline.queue_civitai(hero, "continue")

    class Job:
        fn, args, project = pipeline.upload_civitai, (hero,), hero
    pipeline.cancelled(Job)
    assert store.load(hero).civitai.upload.status == "cancelled"
    pipeline.upload_civitai(hero)  # its job must not run any more
    assert site.requests == []
    pipeline.queue_civitai(hero, "continue")
    pipeline.reconcile(hero, online=False)
    u = store.load(hero).civitai.upload
    assert u.status == "failed" and "restarted" in u.error


def test_the_key_is_not_stored(pipeline, store, hero, site, monkeypatch):
    monkeypatch.setenv("CIVITAI_API_KEY", "very-secret")
    monkeypatch.setattr(pipeline, "civitai_client", lambda key, host: site.client(host))
    pipeline.prepare_civitai(hero)
    upload(pipeline)
    assert "very-secret" not in json.dumps(store.load(hero).model_dump(mode="json"))


# ---------- findings of the review ----------
def hook(site, before):
    """Run before(request) whenever the site is called."""
    from chargen.civitai_api import CivitaiClient

    def handler(request):
        before(request)
        return site(request)
    site.client = lambda host: CivitaiClient("k", host, http=httpx.Client(transport=httpx.MockTransport(handler)), pause=0)


def _loli(p):
    p.rating, p.civitai.fields = "explicit", CivitaiFields(name="loli", version="v1")


@pytest.mark.parametrize("at", ["/api/upload/complete", "/api/v1/image-upload"])
@pytest.mark.parametrize("change, message", [
    (_loli, "adults only"), (lambda p: setattr(p, "rating", "sensitive"), "civitai.red")])
def test_a_change_during_the_upload_stops_it_before_the_next_step(pipeline, store, hero, site, at, change, message):
    pipeline.prepare_civitai(hero)
    hook(site, lambda r: store.update(hero, change) if r.url.path == at else None)
    upload(pipeline)
    u = store.load(hero).civitai.upload
    assert u.status == "failed" and message in u.error and site.calls()[-1] == at


LOST = [httpx.Response(504, text="<html>"), httpx.Response(200, text="<html>"), httpx.Response(200, json={"foo": 1}),
        httpx.ReadTimeout("x")]


@pytest.mark.parametrize("path", TRPC)
@pytest.mark.parametrize("lost", LOST, ids=["gateway", "html", "other json", "timeout"])
def test_after_a_lost_answer_nothing_is_created_again_without_a_look(pipeline, store, hero, site, path, lost):
    pipeline.prepare_civitai(hero)
    site.answers[path] = lost
    upload(pipeline)
    u = store.load(hero).civitai.upload
    assert u.status == "failed" and u.pending and "may have been created" in u.error
    del site.answers[path]
    n = len(site.requests)
    for mode in ("continue", "new"):
        with pytest.raises(PipelineError, match="look at your drafts"):
            pipeline.queue_civitai(hero, mode)
    assert len(site.requests) == n
    pipeline.queue_civitai(hero, "continue", looked=True)
    pipeline.upload_civitai(hero)
    u = store.load(hero).civitai.upload
    assert u.status == "done" and not u.pending


def test_a_restart_before_the_id_was_saved_counts_as_a_lost_answer(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)

    def died(p):
        p.civitai.upload.status, p.civitai.upload.pending = "running", "model"
    store.update(hero, died)
    pipeline.reconcile(hero, online=False)
    with pytest.raises(PipelineError, match="look at your drafts"):
        pipeline.queue_civitai(hero, "continue")


def test_an_id_that_cannot_be_saved_is_named(pipeline, store, hero, site, monkeypatch):
    pipeline.prepare_civitai(hero)
    real = pipeline._set_upload

    def busy(name, **fields):
        if fields.get("model_id"):
            raise PermissionError(13, "in use")
        real(name, **fields)
    monkeypatch.setattr(pipeline, "_set_upload", busy)
    monkeypatch.setattr("chargen.pipeline.SAVE_PAUSE", 0)
    upload(pipeline)
    u = store.load(hero).civitai.upload
    assert "101" in u.error and u.pending == "model" and trpc(site) == TRPC[:1]


@pytest.mark.parametrize("mode, path", [("new", TRPC[0]), ("version", TRPC[1])])
def test_the_earlier_draft_is_kept_until_there_is_another(pipeline, store, hero, site, mode, path):
    pipeline.prepare_civitai(hero)
    upload(pipeline)
    first = store.load(hero).civitai.upload

    class Job:
        fn, args, project = pipeline.upload_civitai, (hero,), hero
    pipeline.queue_civitai(hero, mode)
    pipeline.cancelled(Job)
    u = store.load(hero).civitai.upload
    assert (u.status, u.model_id, u.version_id, u.post_id) == ("done", first.model_id, first.version_id, first.post_id)
    assert "cancelled" in u.error
    site.answers[path] = httpx.Response(400, json={"error": "not today"})
    upload(pipeline, mode=mode)
    u = store.load(hero).civitai.upload
    assert (u.status, u.model_id, u.version_id) == ("done", first.model_id, first.version_id) and "not today" in u.error
    del site.answers[path]
    upload(pipeline, mode=mode)
    u = store.load(hero).civitai.upload
    assert u.status == "done" and u.error is None and u.version_id != first.version_id and u.previous is None


def test_training_waits_for_the_upload(pipeline, store, hero, site):
    (store.dir(hero) / "dataset").mkdir(exist_ok=True)
    (store.dir(hero) / "dataset" / "dataset.toml").write_text("")
    pipeline.prepare_civitai(hero)
    pipeline.queue_civitai(hero, "continue")
    with pytest.raises(PipelineError, match="uploaded to Civitai"):
        pipeline.queue_training(hero, 10, 16, 1e-4)


def test_a_sent_file_is_only_registered_again(pipeline, store, hero, site):
    pipeline.prepare_civitai(hero)
    site.answers[TRPC[2]] = httpx.Response(400, json={"error": "no"})
    upload(pipeline)
    del site.answers[TRPC[2]]
    upload(pipeline)
    assert site.calls().count("/api/upload") == 1 and store.load(hero).civitai.upload.status == "done"


def test_the_real_client_never_lets_the_key_out(pipeline, store, hero, monkeypatch, caplog):
    """Through a started worker, with a key only the real client gets."""
    from chargen.civitai_api import CivitaiClient
    from chargen.worker import Worker
    site, key = FakeSite(chunk=1000), "very-secret"
    monkeypatch.setenv("CIVITAI_API_KEY", key)
    monkeypatch.setattr(pipeline, "civitai_client", lambda k, host: CivitaiClient(
        k, host, http=httpx.Client(transport=httpx.MockTransport(site)), pause=0))
    site.answers[TRPC[3]] = httpx.Response(401, json={"error": "Unauthorized"})
    pipeline.prepare_civitai(hero)
    pipeline.queue_civitai(hero, "continue")
    w = Worker(cleanup=pipeline.cancelled, stop=pipeline.stop_upload, resume=pipeline.resume_uploads)
    w.start()
    w.submit("u", pipeline.upload_civitai, hero)
    w.join()
    assert store.load(hero).civitai.upload.status == "failed"
    own = [r for r in site.requests if r.url.host != "storage.example"]
    assert own and {r.headers.get("authorization") for r in own} == {f"Bearer {key}"}
    assert not any(key in str(r.headers.raw) for r in site.requests if r.url.host == "storage.example")
    assert key not in (store.dir(hero) / "project.json").read_text(encoding="utf-8") and key not in caplog.text


def test_the_version_carries_its_training_settings_range_and_changes(pipeline, store, hero, site):
    store.update(hero, lambda p: setattr(p.civitai, "fields", CivitaiFields(
        name="H", version="v2", strength=0.8, min_strength=0.6, max_strength=1.0, epochs=10, steps=4400,
        notes="Changes:\n- better <hands>")))
    pipeline.prepare_civitai(hero)
    upload(pipeline)
    version = sent(site, "modelVersion.upsert")
    assert version["epochs"] == 10 and version["steps"] == 4400
    assert version["settings"] == {"strength": 0.8, "minStrength": 0.6, "maxStrength": 1.0}
    assert version["description"] == "<p>Changes:</p><ul><li>better &lt;hands&gt;</li></ul>"
