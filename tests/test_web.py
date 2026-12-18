import html
import re

import pytest
from fastapi.testclient import TestClient

from chargen.web.app import create_app
from tests.conftest import png_bytes


class InlineWorker:
    current = None
    last_error = None

    def submit(self, label, fn, *args):
        fn(*args)

    def pending(self):
        return 0


@pytest.fixture
def client(store, pipeline, fake_comfy):
    return TestClient(create_app(store, pipeline, InlineWorker(), fake_comfy, problems=["demo problem"]))


def test_index_and_create(client, store):
    assert client.get("/").status_code == 200
    r = client.post("/projects", data={"name": "hero"}, files={"image": ("hero.png", png_bytes((64, 64)), "image/png")},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/hero/bible"
    assert store.load("hero").bible.trigger == "herochr"  # analyze ran inline
    assert client.get("/files/hero/input/source.png").status_code == 200
    store.create("other", "o.png", png_bytes((8, 8)))
    r = client.get("/files/hero/%2e%2e/other/project.json")
    assert b"/files/hero/%2e%2e/" in r.request.url.raw_path  # sent un-normalised, so it really reaches the route
    assert r.status_code == 404


def test_status_shows_problems(client):
    r = client.get("/status")
    assert "ComfyUI online" in r.text and "demo problem" in r.text
def _create(client):
    client.post("/projects", data={"name": "hero"}, files={"image": ("hero.png", png_bytes((64, 64)), "image/png")})


BIBLE_FORM = {
    "trigger": "HeroChr", "subject": "1girl", "description": "silver hair", "outfit": "red hoodie", "style": "cel",
    "tags_identity": "silver hair, green eyes", "tags_outfit": "red hoodie", "tags_style": "", "tags_other": "smile",
    "outfit_mode": "varied", "style_mode": "locked", "shot_count": "12", "seed": "7", "caption_format": "multi",
    "alt_outfits": "pajamas\nhoodie, jeans", "alt_styles": "sketch", "include_sheet": "on",
    "rating": "safe",
}


def test_bible_save_and_continue(client, store):
    _create(client)
    assert "silver hair" in client.get("/p/hero/bible").text
    client.post("/p/hero/bible", data=BIBLE_FORM | {"action": "save"})
    p = store.load("hero")
    assert p.bible.trigger == "herochr" and p.options.shot_count == 12 and p.options.alt_outfits == ["pajamas", "hoodie, jeans"]
    assert p.bible.tags_in("identity") == ["silver hair", "green eyes"]
    r = client.post("/p/hero/bible", data=BIBLE_FORM | {"action": "continue"}, follow_redirects=False)
    assert r.headers["location"] == "/p/hero/sheet"
    p = store.load("hero")
    assert p.stage == "sheet"
    assert p.panel("front").candidates and all(c.status == "done" for c in p.panel("front").candidates)


def test_continue_requires_trigger(client):
    _create(client)
    r = client.post("/p/hero/bible", data=BIBLE_FORM | {"trigger": "", "action": "continue"})
    assert r.status_code == 400


def test_analyze_error_shows_with_retry(client, store, fake_comfy):
    fake_comfy.fail = True
    _create(client)
    page = client.get("/p/hero/bible").text
    assert "boom" in page and 'action="/p/hero/analyze"' in page
    fake_comfy.fail = False
    client.post("/p/hero/analyze")
    p = store.load("hero")
    assert p.stage == "bible" and p.analyze_error is None
from chargen.vocab import PANEL_KEYS


def _to_sheet(client):
    _create(client)
    client.post("/p/hero/bible", data=BIBLE_FORM | {"action": "continue"})


def _first_done(store, key):
    return next(c.id for c in store.load("hero").panel(key).candidates if c.status == "done")


def test_sheet_flow(client, store):
    _to_sheet(client)
    assert client.post("/p/hero/sheet/done").status_code == 400  # not all approved
    client.post(f"/p/hero/sheet/front/approve/{_first_done(store, 'front')}")
    p = store.load("hero")
    assert all(p.panel(k).candidates for k in PANEL_KEYS)  # others started after front approval
    for key in PANEL_KEYS[1:]:
        client.post(f"/p/hero/sheet/{key}/approve/{_first_done(store, key)}")
    client.post("/p/hero/sheet/back/regenerate", data={"notes": "braid", "prompt_override": ""})
    assert store.load("hero").panel("back").notes == "braid"
    r = client.post("/p/hero/sheet/side/upload", files={"image": ("s.png", png_bytes((64, 64)), "image/png")})
    assert r.status_code == 200
    assert store.load("hero").panel("side").approved.startswith("u")
    r = client.post("/p/hero/sheet/done", follow_redirects=False)
    assert r.headers["location"] == "/p/hero/shots"
    assert store.load("hero").stage == "shotlist"


def test_sheet_shows_mismatch_flags_and_rejects_bad_uploads(client, store, fake_comfy):
    fake_comfy.tags = "1girl, solo, upper body, white_background"  # every render reads as "upper body"
    _to_sheet(client)
    assert "cropped instead of full body" in client.get("/p/hero/sheet").text
    r = client.post("/p/hero/sheet/front/upload", files={"image": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400 and "not a usable image" in r.text



class QueueWorker(InlineWorker):
    """Like the real worker: jobs wait until run_all()."""
    def __init__(self):
        self.jobs = []

    def submit(self, label, fn, *args):
        self.jobs.append((fn, args))

    def pending(self):
        return len(self.jobs)

    def run_all(self):
        while self.jobs:
            fn, args = self.jobs.pop(0)
            fn(*args)


def test_analyze_retry_with_a_queuing_worker(store, pipeline, fake_comfy):
    worker = QueueWorker()
    client = TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))
    fake_comfy.fail = True
    client.post("/projects", data={"name": "hero"}, files={"image": ("h.png", png_bytes((64, 64)), "image/png")})
    worker.run_all()
    assert "Retry analysis" in client.get("/p/hero/bible").text
    fake_comfy.fail = False
    client.post("/p/hero/analyze")
    page = client.get("/p/hero/bible").text
    assert "Retry analysis" not in page and "Analyzing" in page  # error cleared, polling until the job runs
    worker.run_all()
    assert store.load("hero").stage == "bible"


def test_analyze_never_overwrites_a_bible_in_progress(client, store):
    _create(client)
    client.post("/p/hero/bible", data=BIBLE_FORM | {"description": "my edit", "action": "continue"})
    assert client.post("/p/hero/analyze", follow_redirects=False).status_code == 409
    p = store.load("hero")
    assert p.bible.description == "my edit" and p.stage == "sheet"


def test_late_duplicate_analyze_job_is_a_no_op(client, store, pipeline):
    _create(client)
    client.post("/p/hero/bible", data=BIBLE_FORM | {"description": "my edit", "action": "continue"})
    pipeline.analyze("hero")  # e.g. a duplicate that was still queued
    p = store.load("hero")
    assert p.bible.description == "my edit" and p.stage == "sheet"


@pytest.mark.parametrize("field,value", [("seed", "abc"), ("shot_count", ""), ("shot_count", "0"), ("outfit_mode", "x")])
def test_bad_bible_values_are_a_400(client, field, value):
    _create(client)
    r = client.post("/p/hero/bible", data=BIBLE_FORM | {field: value, "action": "save"})
    assert r.status_code == 400


def test_empty_seed_means_zero(client, store):
    _create(client)
    client.post("/p/hero/bible", data=BIBLE_FORM | {"seed": "", "action": "save"})
    assert store.load("hero").options.seed == 0


@pytest.mark.parametrize("path", ["/p/nope/sheet/done", "/p/nope/sheet/front/approve/c1",
                                  "/p/nope/sheet/front/regenerate", "/p/bad%20name/sheet/done"])
def test_sheet_routes_404_for_unknown_projects(client, path):
    assert client.post(path).status_code == 404


def test_sheet_forms_survive_polling(client, store):
    _to_sheet(client)
    page = client.get("/p/hero/sheet").text
    assert 'id="forms-back"' in page and 'hx-preserve="true"' in page
def _to_shots(client, store):
    _to_sheet(client)
    for key in PANEL_KEYS:
        client.post(f"/p/hero/sheet/{key}/approve/{_first_done(store, key)}")
    client.post("/p/hero/sheet/done")


def test_shot_list_edit_and_generate(client, store):
    _to_shots(client, store)
    assert "s001" in client.get("/p/hero/shots").text
    plan = [s for s in store.load("hero").shots if s.panel is None]
    assert len(plan) == 12
    client.post("/p/hero/shots/s001", data={"framing": "close_up", "angle": "front", "pose": "standing",
                                            "expression": "sad", "background": "night", "outfit": "", "style": "sketch"})
    s = store.load("hero").shot("s001")
    assert (s.framing, s.expression, s.outfit, s.style) == ("close_up", "sad", None, "sketch")
    assert client.post("/p/hero/shots/s001", data={"framing": "nope", "angle": "front", "pose": "standing",
                       "expression": "sad", "background": "night"}).status_code == 400
    client.post("/p/hero/shots/s002/delete")
    client.post("/p/hero/shots/add")
    ids = [s.id for s in store.load("hero").shots]
    assert "s002" not in ids and "s013" in ids
    r = client.post("/p/hero/shots/generate", follow_redirects=False)
    assert r.headers["location"] == "/p/hero/review"
    p = store.load("hero")
    assert p.stage == "review"
    assert all(len(s.candidates) == 2 for s in p.shots if s.panel is None)


def test_shot_edits_are_refused_while_the_shot_renders(client, store, pipeline):
    # Batch D review M1: an image rendered for the old axes would be filed under the new ones.
    _to_shots(client, store)
    before = store.load("hero").shot("s001").framing
    pipeline.queue_candidates("hero", ("shot", "s001"), 1)  # queued, not rendered yet
    r = client.post("/p/hero/shots/s001", data={"framing": "close_up" if before != "close_up" else "full_body",
                                                "angle": "front", "pose": "standing",
                                                "expression": "sad", "background": "night"})
    assert r.status_code == 409
    assert client.post("/p/hero/shots/s001/delete").status_code == 409
    assert store.load("hero").shot("s001").framing == before


@pytest.mark.parametrize("path", ["/p/nope/shots/add", "/p/nope/shots/generate", "/p/nope/shots/s001/delete"])
def test_shot_routes_404_for_unknown_projects(client, path):
    assert client.post(path).status_code == 404
def test_review_flow(client, store):
    _to_shots(client, store)
    client.post("/p/hero/shots/generate")
    page = client.get("/p/hero/review").text
    assert "Coverage" in page and 'data-key="1"' in page
    shots = [s for s in store.load("hero").shots if s.panel is None]
    for s in shots:
        client.post(f"/p/hero/review/{s.id}/pick/{s.candidates[0].id}")
    client.post(f"/p/hero/review/{shots[0].id}/reject")
    assert store.load("hero").shot(shots[0].id).rejected
    client.post(f"/p/hero/review/{shots[1].id}/regenerate", data={"prompt_override": ""})
    assert len(store.load("hero").shot(shots[1].id).candidates) == 4
    client.post("/p/hero/review/fill", data={"axis": "angle", "value": "back"})
    new = store.load("hero").shots[-1]
    assert new.angle == "back" and len(new.candidates) == 2
    r = client.post("/p/hero/review/done", follow_redirects=False)
    assert r.headers["location"] == "/p/hero/captions"
    p = store.load("hero")
    assert p.stage == "captions"
    assert p.shot(shots[2].id).tags_caption.startswith("1girl, solo, herochr")


def test_review_shows_mismatches_and_rejects_bad_uploads(client, store, fake_comfy):
    _to_shots(client, store)
    store.update("hero", lambda p: setattr(p.shot("s001"), "angle", "back"))
    fake_comfy.tags = "1girl, solo, looking at viewer, full body"  # every render reads as frontal
    client.post("/p/hero/shots/generate")
    page = client.get("/p/hero/review").text
    assert "not seen from behind" in page
    s = store.load("hero").shot("s001")
    client.post(f"/p/hero/review/s001/pick/{s.candidates[0].id}")
    assert "contradict their plan" in client.get("/p/hero/review").text  # coverage panel warning
    r = client.post("/p/hero/review/s001/upload", files={"image": ("x.png", b"nope", "image/png")})
    assert r.status_code == 400


@pytest.mark.parametrize("path", ["/p/nope/review/done", "/p/nope/review/fill", "/p/nope/review/s001/reject"])
def test_review_routes_404_for_unknown_projects(client, path):
    assert client.post(path, data={"axis": "angle", "value": "back"}).status_code == 404


def test_review_unknown_shot_is_404(client, store):
    _to_shots(client, store)
    assert client.post("/p/hero/review/zzz/reject").status_code == 404


def test_review_forms_survive_polling(client, store):
    _to_shots(client, store)
    client.post("/p/hero/shots/generate")
    page = client.get("/p/hero/review").text
    assert 'id="forms-s001"' in page and 'hx-preserve="true"' in page
def test_captions_bulk_and_export(client, store):
    _to_shots(client, store)
    client.post("/p/hero/shots/generate")
    for s in [s for s in store.load("hero").shots if s.panel is None]:
        client.post(f"/p/hero/review/{s.id}/pick/{s.candidates[0].id}")
    client.post("/p/hero/review/done")
    assert "herochr" in client.get("/p/hero/captions").text

    client.post("/p/hero/captions/s001", data={"tags_caption": "1girl, solo, herochr, custom", "nl_caption": "herochr waves."})
    assert store.load("hero").shot("s001").tags_caption.endswith("custom")
    client.post("/p/hero/captions/bulk", data={"op": "add", "value": "masterpiece", "replacement": ""})
    client.post("/p/hero/captions/bulk", data={"op": "remove", "value": "custom", "replacement": ""})
    s = store.load("hero").shot("s001")
    assert s.tags_caption == "1girl, solo, herochr, masterpiece"
    client.post("/p/hero/captions/bulk", data={"op": "replace", "value": "waves", "replacement": "smiles"})
    assert store.load("hero").shot("s001").nl_caption == "herochr smiles."

    r = client.post("/p/hero/export")
    assert r.status_code == 200 and "dataset.toml" in r.text
    assert store.load("hero").stage == "done"
    assert (store.dir("hero") / "dataset" / "images" / "s001.txt").exists()


def test_trigger_check_flags_missing(client, store):
    test_captions_bulk_and_export(client, store)
    client.post("/p/hero/captions/s001", data={"tags_caption": "1girl, solo", "nl_caption": "a girl."})
    assert "missing trigger" in client.get("/p/hero/captions").text


@pytest.mark.parametrize("path", ["/p/nope/captions/bulk", "/p/nope/export", "/p/nope/captions/s001"])
def test_caption_routes_404_for_unknown_projects(client, path):
    assert client.post(path, data={"op": "add", "value": "x"}).status_code == 404


def test_caption_edit_of_unknown_shot_is_404(client, store):
    _to_shots(client, store)
    assert client.post("/p/hero/captions/zzz", data={"tags_caption": "a", "nl_caption": "b"}).status_code == 404



def _queue_client(store, pipeline, fake_comfy):
    worker = QueueWorker()
    return TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[])), worker


def _reviewed(store, pipeline, fake_comfy):
    """A project whose shots are rendered and picked, via a queuing worker."""
    client, worker = _queue_client(store, pipeline, fake_comfy)
    client.post("/projects", data={"name": "hero"}, files={"image": ("h.png", png_bytes((64, 64)), "image/png")})
    worker.run_all()
    client.post("/p/hero/bible", data=BIBLE_FORM | {"action": "continue"})
    worker.run_all()
    client.post(f"/p/hero/sheet/front/approve/{_first_done(store, 'front')}")
    worker.run_all()
    for key in PANEL_KEYS[1:]:
        client.post(f"/p/hero/sheet/{key}/approve/{_first_done(store, key)}")
    client.post("/p/hero/sheet/done")
    return client, worker


def test_double_generate_queues_once(store, pipeline, fake_comfy):
    client, worker = _reviewed(store, pipeline, fake_comfy)
    client.post("/p/hero/shots/generate")
    client.post("/p/hero/shots/generate")
    assert all(len(s.candidates) == 2 for s in store.load("hero").shots if s.panel is None)


def test_rendered_shots_cannot_be_edited_or_rerolled(store, pipeline, fake_comfy):
    client, worker = _reviewed(store, pipeline, fake_comfy)
    client.post("/p/hero/shots/generate")
    worker.run_all()
    r = client.post("/p/hero/shots/s001", data={"framing": "close_up", "angle": "front", "pose": "standing",
                                                "expression": "sad", "background": "night"})
    assert r.status_code == 409
    assert client.post("/p/hero/shots/reroll").status_code == 409
    assert client.post("/p/hero/shots/sheet_front", data={"framing": "close_up", "angle": "front", "pose": "standing",
                                                         "expression": "sad", "background": "night"}).status_code == 400
    assert client.post("/p/hero/shots/sheet_front/delete").status_code == 400


def _captioned(store, pipeline, fake_comfy):
    client, worker = _reviewed(store, pipeline, fake_comfy)
    client.post("/p/hero/shots/generate")
    worker.run_all()
    for s in [s for s in store.load("hero").shots if s.panel is None]:
        client.post(f"/p/hero/review/{s.id}/pick/{s.candidates[0].id}")
    client.post("/p/hero/review/done")
    return client, worker


def test_caption_edits_wait_for_running_caption_jobs(store, pipeline, fake_comfy):
    client, worker = _captioned(store, pipeline, fake_comfy)
    assert client.post("/p/hero/captions/bulk", data={"op": "add", "value": "masterpiece"}).status_code == 409
    worker.run_all()
    assert client.post("/p/hero/captions/bulk", data={"op": "add", "value": "masterpiece"}).status_code == 200
    client.post("/p/hero/review/done")  # again: only images without captions are re-queued -> none
    assert worker.pending() == 0
    assert "masterpiece" in store.load("hero").shot("s001").tags_caption


def test_picking_another_image_after_captioning_recaptions_it(store, pipeline, fake_comfy):
    client, worker = _captioned(store, pipeline, fake_comfy)
    worker.run_all()
    client.post("/p/hero/captions/s001", data={"tags_caption": "1girl, solo, herochr, old", "nl_caption": "herochr old."})
    other = store.load("hero").shot("s001").candidates[1].id
    client.post(f"/p/hero/review/s001/pick/{other}")
    s = store.load("hero").shot("s001")
    assert s.tags_caption == "" and s.nl_caption == ""  # the old image's caption is gone
    worker.run_all()
    assert store.load("hero").shot("s001").tags_caption.startswith("1girl, solo, herochr")


def test_bulk_tag_ops_normalize_and_replace_whole_tags(client, store):
    test_captions_bulk_and_export(client, store)
    client.post("/p/hero/captions/s001", data={"tags_caption": "1girl, solo, herochr, long hair, bowtie, bow, rainbow",
                                               "nl_caption": "herochr shows her bow there."})
    client.post("/p/hero/captions/bulk", data={"op": "add", "value": "Long_Hair"})
    assert store.load("hero").shot("s001").tags_caption.count("long hair") == 1
    client.post("/p/hero/captions/bulk", data={"op": "replace", "value": "bow", "replacement": "ribbon"})
    client.post("/p/hero/captions/bulk", data={"op": "replace", "value": "her", "replacement": "his"})
    s = store.load("hero").shot("s001")
    assert s.tags_caption == "1girl, solo, herochr, long hair, bowtie, ribbon, rainbow"
    assert s.nl_caption == "herochr shows his ribbon there."
    client.post("/p/hero/captions/bulk", data={"op": "remove", "value": "Long_Hair"})
    assert "long hair" not in store.load("hero").shot("s001").tags_caption
    assert client.post("/p/hero/captions/bulk", data={"op": "nope", "value": "x"}).status_code == 400


def test_export_file_errors_are_shown(client, store):
    test_captions_bulk_and_export(client, store)
    store.update("hero", lambda p: setattr(p, "stage", "captions"))
    s = store.load("hero").shot("s001")
    store.path("hero", s.approved_path()).write_bytes(b"corrupt")
    r = client.post("/p/hero/export")
    assert r.status_code == 200 and "export failed" in r.text
    assert store.load("hero").stage == "captions"


def test_trigger_check_is_whole_word(client, store):
    test_captions_bulk_and_export(client, store)
    client.post("/p/hero/captions/s001", data={"tags_caption": "1girl, solo, herochrx", "nl_caption": "herochrx waves."})
    assert "missing trigger" in client.get("/p/hero/captions").text


def test_every_htmx_poll_filter_compiles(store, pipeline, fake_comfy):
    # Batch F re-review: htmx rewrites bare identifiers in a trigger filter (an arrow function's parameter too)
    # and silently drops a filter that no longer compiles, so the page then polls over the user's typing.
    import html, json, re, shutil, subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    client, worker = _captioned(store, pipeline, fake_comfy)  # caption jobs pending: the captions page polls
    pipeline.queue_candidates("hero", ("panel", "back"), 1)    # a queued render: sheet and review pages poll
    pipeline.queue_candidates("hero", ("shot", "s001"), 1)
    store.update("hero", lambda p: setattr(p.training, "status", "running"))  # the test page polls while training
    filters = []
    for page in ("sheet", "review", "captions", "test"):
        text = client.get(f"/p/hero/{page}").text
        found = [html.unescape(m) for m in re.findall(r'hx-trigger="every \d+s (\[.*?\])"', text)]
        assert found, f"{page} page does not poll"
        filters += found
    script = Path(__file__).parent / "htmx_filter_check.js"
    out = subprocess.run([node, str(script), json.dumps(filters)], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["OK"] * len(filters), out


def test_no_trigger_shows_one_warning(client, store):
    test_captions_bulk_and_export(client, store)
    store.update("hero", lambda p: setattr(p.bible, "trigger", ""))
    page = client.get("/p/hero/captions").text
    assert "No trigger word is set" in page and "missing trigger" not in page


def test_images_are_zoomable_with_known_size(client, store):
    # user feedback: candidates were too small to judge; the lightbox opens a zoomable image large
    import re
    _to_sheet(client)
    page = client.get("/p/hero/sheet").text
    imgs = re.findall(r"<img [^>]*>", page.split('id="lightbox"')[0])  # page content, not the lightbox itself
    assert imgs and all('class="zoomable"' in i for i in imgs)
    # real width/height reserve the space before lazy images load, so a restored scroll position is accurate
    assert all(re.search(r'width="\d+" height="\d+"', i) for i in imgs)
    assert 'id="lightbox"' in page and "/static/app.js" in page


def test_static_app_js_is_served(client):
    r = client.get("/static/app.js")
    assert r.status_code == 200 and "lightbox" in r.text and "sessionStorage" in r.text


def test_static_assets_are_cache_busted(client):
    # user feedback: a cached old app.css (without height:auto) stretched every thumbnail to its height attribute
    import re
    page = client.get("/").text
    for asset in ("app.css", "app.js", "htmx.min.js"):
        assert re.search(rf'/static/{re.escape(asset)}\?v=\d+', page), asset


def test_header_stepper_marks_current_page_and_done_stages(client, store):
    _create(client)
    client.post("/p/hero/bible", data=BIBLE_FORM | {"action": "continue"})  # stage -> sheet
    page = client.get("/p/hero/sheet").text
    assert 'class="step current" href="/p/hero/sheet"' in page
    assert 'class="step done" href="/p/hero/bible"' in page
    assert 'class="step" href="/p/hero/review"' in page


def test_index_shows_project_cards(client, store):
    _create(client)
    page = client.get("/").text
    assert 'href="/p/hero"' in page and "/files/hero/input/source.png" in page
    assert '<span class="pill stage">Bible</span>' in page  # analysis ran inline: the project is at the bible


def test_index_lists_an_unreadable_project(client, store):
    _create(client)
    (store.dir("hero") / "project.json").write_text("{ not json", encoding="utf-8")
    page = client.get("/")
    assert page.status_code == 200 and 'href="/p/hero/delete"' in page.text and ">unreadable<" in page.text  # it cannot be opened


def test_bible_form_posts_the_fields_the_route_reads(client):
    # the redesign must not drift field names: every field the route reads is rendered, and nothing extra
    import re
    _create(client)
    page = client.get("/p/hero/bible").text
    form = page.split('id="bible"', 1)[1].split("</form>", 1)[0]
    names = set(re.findall(r'<(?:input|select|textarea)[^>]*\bname="([^"]+)"', form))
    names |= set(re.findall(r'<button[^>]*\bname="([^"]+)"', form))
    assert names == set(BIBLE_FORM) | {"action"}
    for field, values in {"outfit_mode": {"fixed", "varied"}, "style_mode": {"locked", "varied"},
                          "caption_format": {"multi", "tags", "nl", "single"}}.items():
        found = set(re.findall(rf'name="{field}" value="([^"]+)"', form))
        assert found == values, field
        assert len(re.findall(rf'name="{field}" value="[^"]+" checked', form)) == 1, field


def test_export_leads_to_the_test_step(client, store):
    test_captions_bulk_and_export(client, store)
    page = client.post("/p/hero/export").text
    assert 'href="/p/hero/test"' in page and "Continue to Test" in page
    assert client.get("/p/hero", follow_redirects=False).headers["location"] == "/p/hero/test"
    page = client.get("/p/hero/captions").text
    assert 'class="step done current" href="/p/hero/captions"' in page
    assert 'class="step" href="/p/hero/test"' in page  # the last step is not done just because of the export


def test_export_refused_while_training(client, store):
    test_captions_bulk_and_export(client, store)
    store.update("hero", lambda p: setattr(p.training, "status", "running"))
    page = client.post("/p/hero/export").text
    assert "a training is queued or running" in page and "Continue to Test" not in page


# ---------- concept projects ----------
def test_create_concept_project(client, store):
    files = [("image", ("a.png", png_bytes(), "image/png")), ("image", ("b.png", png_bytes(), "image/png"))]
    r = client.post("/projects", data={"name": "uni", "kind": "outfit"}, files=files, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/uni/bible"
    p = store.load("uni")
    assert p.bible.concept_type == "outfit" and len(p.input_images) == 2
    page = client.get("/").text
    assert 'src="/files/uni/input/ref1.png"' in page and ">outfit<" in page


def test_character_project_takes_one_illustration(client):
    files = [("image", ("a.png", png_bytes(), "image/png"))] * 2
    assert client.post("/projects", data={"name": "two", "kind": "character"}, files=files).status_code == 400
    one = [("image", ("a.png", png_bytes(), "image/png"))]
    assert client.post("/projects", data={"name": "x", "kind": "pose"}, files=one).status_code == 400
    six = [("image", ("a.png", png_bytes(), "image/png"))] * 6
    assert client.post("/projects", data={"name": "y", "kind": "action"}, files=six).status_code == 400


def test_new_project_form_offers_the_kinds(client):
    page = client.get("/").text
    assert 'name="kind" value="character" checked' in page and 'value="outfit"' in page and 'value="action"' in page
    assert 'name="image" accept="image/*" multiple' in page


@pytest.fixture
def analyzed_concept(store, pipeline, fake_comfy):
    from tests.conftest import CONCEPT_ANALYSIS
    store.create_concept("uni", "action", [("a.png", png_bytes()), ("b.png", png_bytes())])
    fake_comfy.llm.analysis = CONCEPT_ANALYSIS
    fake_comfy.tags = "1girl, solo, hug, carrying, black hair, smile, white background"
    pipeline.analyze("uni")
    return "uni"


CONCEPT_FORM = {"trigger": "UniCpt", "description": "a hug", "people": "2", "setting": "at a bar counter",
                "concept_tags": "hug, carrying", "style": "anime", "style_mode": "varied",
                "alt_styles": "sketch\nwatercolor (medium)", "caption_format": "multi", "shot_count": "12", "seed": "3",
                "pool_hair_color": "red hair\nBlack Hair", "genders": "men", "action": "save"}


def test_concept_bible_page(client, analyzed_concept):
    page = client.get(f"/p/{analyzed_concept}/bible").text
    assert "Concept bible" in page and "Identity" not in page
    assert 'name="concept_tags"' in page and 'name="setting"' in page and 'name="people"' in page
    assert 'data-add-tag="black hair"' in page  # what the tagger saw, as clickable chips
    assert 'name="pool_hair_color"' in page and 'name="outfit_mode"' not in page and "include_sheet" not in page
    assert page.count('src="/files/uni/input/ref') == 2  # every reference


def test_concept_bible_save(client, store, analyzed_concept):
    name = analyzed_concept
    assert client.post(f"/p/{name}/bible", data=CONCEPT_FORM).status_code == 200
    p = store.load(name)
    assert p.bible.trigger == "unicpt" and p.bible.tags == ["hug", "carrying"] and p.bible.people == 2
    assert p.bible.setting == "at a bar counter" and p.bible.description == "a hug"
    assert p.options.subject_pool["hair_color"] == ["red hair", "black hair"]
    assert p.options.subject_pool["gender"] == ["1boy"]
    assert p.options.shot_count == 12 and p.options.alt_styles == ["sketch", "watercolor (medium)"]
    assert "red hair" in client.get(f"/p/{name}/bible").text


def test_concept_bible_rejects_unknown_genders(client, store, analyzed_concept):
    name = analyzed_concept
    assert client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "girls"}).status_code == 400
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "both", "pool_gender": "1other"})
    assert store.load(name).options.subject_pool["gender"] == ["1girl", "1boy"]  # the option, not a free list


def test_outfit_concepts_have_no_people_count_or_outfit_pool(client, store, pipeline, fake_comfy):
    store.create_concept("suit", "outfit", [("a.png", png_bytes())])
    pipeline.analyze("suit")
    page = client.get("/p/suit/bible").text
    assert 'name="people"' not in page and 'name="pool_outfit"' not in page
    client.post("/p/suit/bible", data=CONCEPT_FORM | {"people": "3"})
    assert store.load("suit").bible.people == 1


def test_changing_people_recasts_unrendered_shots(client, store, analyzed_concept):
    from chargen.kinds.concept import CONCEPT
    name = analyzed_concept
    store.update(name, lambda p: p.shots.extend(CONCEPT.generate_shots(p)[:3]))
    # a failed render: an image (or a queued one) would refuse the change (final review: shots_drawn)
    store.update(name, lambda p: p.shots[0].candidates.append(
        __import__("chargen.models", fromlist=["Candidate"]).Candidate(id="c1", seed=1, status="failed")))
    assert client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "3"}).status_code == 200
    shots = store.load(name).shots
    assert len(shots[0].cast) == 1 and all(len(s.cast) == 3 for s in shots[1:])  # a rendered shot keeps its cast
    assert all(s.background.startswith("set_") for s in shots[1:])  # the new setting replaces random backgrounds


@pytest.fixture
def concept_with_shots(store, analyzed_concept, pipeline):
    """The analyzed action concept with an approved mannequin sheet and a planned shot list."""
    name = analyzed_concept
    for key in ["front", "three_quarter", "side"]:
        (cid,) = pipeline.queue_candidates(name, ("panel", key), 1)
        pipeline.render_panel(name, key, cid)
        pipeline.approve(name, ("panel", key), cid)
    store.update(name, lambda p: setattr(p.options, "shot_count", 4))
    pipeline.finish_sheet(name)
    return name


def test_concept_sheet_page(client, concept_with_shots):
    page = client.get(f"/p/{concept_with_shots}/sheet").text
    assert "Concept sheet" in page and "mannequin" in page and "Character sheet" not in page


def test_concept_shot_list_shows_the_cast(client, store, concept_with_shots):
    name = concept_with_shots
    p = store.load(name)
    page = client.get(f"/p/{name}/shots").text
    assert "<th>people</th>" in page and "alt outfit" not in page and "<th>pose</th>" not in page
    assert p.shots[0].cast[0].describe() in page and f"/p/{name}/shots/{p.shots[0].id}/cast" in page


def test_reroll_cast_route(client, store, concept_with_shots):
    name = concept_with_shots
    sid = store.load(name).shots[0].id
    casts = set()
    for _ in range(4):
        assert client.post(f"/p/{name}/shots/{sid}/cast").status_code == 200
        casts.add(str(store.load(name).shot(sid).cast))
    assert len(casts) > 1 and len(store.load(name).shot(sid).cast) == store.load(name).bible.people


def test_reroll_cast_is_for_concepts_only(client, store, project):
    from chargen.models import Shot
    store.update(project, lambda p: p.shots.append(Shot(id="s001", framing="full_body", angle="front",
                                                        pose="standing", expression="smile", background="white")))
    assert client.post(f"/p/{project}/shots/s001/cast").status_code == 400


def test_concept_shot_edit_keeps_the_cast(client, store, concept_with_shots):
    name = concept_with_shots
    s = store.load(name).shots[0]
    form = {"framing": "upper_body", "angle": "side", "expression": "smile", "background": "park",
            "style": "", "outfit": "ignored"}
    assert client.post(f"/p/{name}/shots/{s.id}", data=form).status_code == 200
    t = store.load(name).shot(s.id)
    assert t.framing == "upper_body" and t.pose == "action" and t.cast == s.cast and t.outfit is None


def test_review_shows_cast_and_reference_legend(client, store, pipeline, concept_with_shots):
    name = concept_with_shots
    s = store.load(name).shots[0]
    (cid,) = pipeline.queue_candidates(name, ("shot", s.id), 1)
    pipeline.render_shot(name, s.id, cid)
    page = client.get(f"/p/{name}/review").text
    assert s.cast[0].describe() in page
    assert "&lt;image1&gt; " in page and "mannequin" in page  # what <image1> was, for prompt overrides
    assert "cast.hair_color" in page


def test_review_fill_accepts_cast_traits(client, store, concept_with_shots):
    name = concept_with_shots
    before = len(store.load(name).shots)
    r = client.post(f"/p/{name}/review/fill", data={"axis": "cast.hair_color", "value": "red hair"})
    assert r.status_code == 200
    p = store.load(name)
    assert len(p.shots) == before + 1 and p.shots[-1].cast[0].hair_color == "red hair"
    bad = client.post(f"/p/{name}/review/fill", data={"axis": "cast.hair_color", "value": "green hair"})
    assert bad.status_code == 400
    assert client.post(f"/p/{name}/review/fill", data={"axis": "cast.mood", "value": "x"}).status_code == 400


def test_concept_wording_on_the_test_page(client, analyzed_concept):
    page = client.get(f"/p/{analyzed_concept}/test").text
    assert "should <em>not</em> show the action" in page and "look like the character" not in page


def test_character_wording_on_the_test_page(client, project):
    assert "should <em>not</em> look like the character" in client.get(f"/p/{project}/test").text


def test_people_cannot_change_once_the_sheet_has_images(client, store, concept_with_shots):
    name = concept_with_shots
    before = store.load(name).bible.people
    form = CONCEPT_FORM | {"genders": store.load(name).bible.genders}
    r = client.post(f"/p/{name}/bible", data=form | {"people": str(before + 1), "setting": ""})
    assert r.status_code == 409
    assert store.load(name).bible.people == before and store.load(name).bible.trigger != "unicpt2"
    ok = client.post(f"/p/{name}/bible", data=form | {"people": str(before), "trigger": "unicpt2"})
    assert ok.status_code == 200 and store.load(name).bible.trigger == "unicpt2"  # other edits still save


def test_a_setting_edit_keeps_backgrounds_when_it_stays_set(client, store, analyzed_concept):
    from chargen.kinds.concept import CONCEPT
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM)  # setting on, people 2
    store.update(name, lambda p: p.shots.extend(CONCEPT.generate_shots(p)[:6]))
    before = [s.background for s in store.load(name).shots]
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"setting": "at a hotel bar"})
    assert [s.background for s in store.load(name).shots] == before
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"setting": ""})
    assert not any(s.background.startswith("set_") for s in store.load(name).shots)


def test_the_outfit_pool_survives_an_outfit_concept_save(client, store, pipeline):
    store.create_concept("suit2", "outfit", [("a.png", png_bytes())])
    pipeline.analyze("suit2")
    pool = store.load("suit2").options.subject_pool
    before = {k: v for k, v in pool.items() if k.partition(":")[0] == "outfit"}
    assert "outfit:1girl" in before
    assert 'name="pool_outfit:1girl"' not in client.get("/p/suit2/bible").text
    client.post("/p/suit2/bible", data=CONCEPT_FORM | {"genders": "both"})
    after = store.load("suit2").options.subject_pool
    assert {k: v for k, v in after.items() if k.partition(":")[0] == "outfit"} == before


def test_cast_values_no_longer_in_the_pool_get_no_fill_button(client, store, concept_with_shots):
    name = concept_with_shots
    hair = store.load(name).shots[0].cast[0].hair_color
    store.update(name, lambda p: p.options.subject_pool.__setitem__("hair_color", ["green hair"]))
    page = client.get(f"/p/{name}/review").text
    assert f'name="value" value="{hair}"' not in page


def test_one_gender_cast_values_can_be_filled(client, store, concept_with_shots):
    name = concept_with_shots
    store.update(name, lambda p: p.options.subject_pool.update(
        {"gender": ["1girl", "1boy"], "hair_style:1boy": ["buzz cut"]}))
    assert client.post(f"/p/{name}/review/fill", data={"axis": "cast.hair_style", "value": "buzz cut"}).status_code < 400
    shot = store.load(name).shots[-1]
    assert shot.cast[0].hair_style == "buzz cut" and shot.cast[0].gender == "1boy"
    assert 'name="value" value="buzz cut"' in client.get(f"/p/{name}/review").text  # its +1 button shows


def test_a_hidden_genders_values_are_refused(client, store, concept_with_shots):
    name = concept_with_shots
    store.update(name, lambda p: p.options.subject_pool.update({"gender": ["1girl"], "hair_style:1boy": ["buzz cut"]}))
    assert client.post(f"/p/{name}/review/fill", data={"axis": "cast.hair_style", "value": "buzz cut"}).status_code == 400


def _page_pool(page: str) -> dict[str, str]:
    """The pool textareas of a bible page, as its form would post them."""
    return {m[1]: html.unescape(m[2]) for m in re.finditer(r'<textarea name="(pool_[^"]+)"[^>]*>([^<]*)</textarea>', page)}


def test_a_bible_save_keeps_every_pool_list(client, store, analyzed_concept):
    # batch B review: the page had no boxes for the per-gender lists, so every first save dropped them
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "both"})
    before = store.load(name).options.subject_pool
    assert any(":" in k for k in before)
    form = _page_pool(client.get(f"/p/{name}/bible").text)
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "both"} | form)
    assert store.load(name).options.subject_pool == before


def test_gendered_pool_boxes_follow_the_gender_option(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {
        "genders": "both", "pool_hair_style:1girl": "Hime Cut\nbob cut", "pool_hair_style:1boy": "buzz cut"})
    pool = store.load(name).options.subject_pool
    assert pool["hair_style:1girl"] == ["hime cut", "bob cut"] and pool["hair_style:1boy"] == ["buzz cut"]
    page = client.get(f"/p/{name}/bible").text
    assert 'name="pool_hair_style:1girl"' in page and 'name="pool_hair_style:1boy"' in page and "hime cut" in page
    assert 'name="pool_skin:1girl"' not in page  # only body, hair style and outfit have per-gender lists
    # both genders' boxes are always on the page (so a switch of "Who" posts them); the unused one is dimmed
    assert 'data-alt-for="genders" data-alt-when="women both"' in page
    assert 'data-alt-for="genders" data-alt-when="men both"' in page

    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "men", "pool_hair_style:1boy": "undercut"})
    pool = store.load(name).options.subject_pool
    assert pool["hair_style:1boy"] == ["undercut"]
    assert pool["hair_style:1girl"] == ["hime cut", "bob cut"]  # not posted: kept
    assert 'name="pool_hair_style:1girl"' in client.get(f"/p/{name}/bible").text  # dimmed, still on the page


def test_switching_who_keeps_the_other_genders_lists(client, store, analyzed_concept):
    # batch D review: a women-only page saved as "both" must not wipe the men's lists
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "women"})
    before = store.load(name).options.subject_pool
    assert before["hair_style:1boy"]
    form = _page_pool(client.get(f"/p/{name}/bible").text)
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "both"} | form)
    after = store.load(name).options.subject_pool
    assert {k: v for k, v in after.items() if k != "gender"} == {k: v for k, v in before.items() if k != "gender"}


def test_a_save_keeps_per_gender_lists_the_page_has_no_box_for(client, store, analyzed_concept):
    # batch D review: a hand-made "body:1other" (valid, never dealt by the Who option) was dropped by every save
    name = analyzed_concept
    store.update(name, lambda p: p.options.subject_pool.update({"body:1other": ["lanky"]}))
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "both"})
    assert store.load(name).options.subject_pool["body:1other"] == ["lanky"]


def test_each_gendered_trait_starts_its_own_row(client, analyzed_concept):
    # batch D review: in one grid the outfit's three boxes split across two rows
    page = client.get(f"/p/{analyzed_concept}/bible").text
    names = re.findall(r'<textarea name="pool_([^"]+)"', page)
    assert names[:3] == ["age", "skin", "hair_color"]  # the traits without per-gender lists first
    for dim in ("body", "hair_style", "outfit"):
        assert names[names.index(dim):names.index(dim) + 3] == [dim, f"{dim}:1girl", f"{dim}:1boy"]
    assert page.count('class="field pool-start"') == 3


def test_an_emptied_gender_box_removes_its_list(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "both", "pool_hair_style:1boy": "buzz cut"})
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"genders": "both", "pool_hair_style:1boy": ""})
    assert "hair_style:1boy" not in store.load(name).options.subject_pool


def test_too_many_uploads_are_refused_before_reading(client):
    many = [("image", ("a.png", png_bytes(), "image/png"))] * 7
    assert client.post("/projects", data={"name": "z", "kind": "outfit"}, files=many).status_code == 400


def test_gender_option_sets_the_pool_and_the_panels(client, store, pipeline):
    store.create_concept("suit3", "outfit", [("a.png", png_bytes())])
    pipeline.analyze("suit3")
    page = client.get("/p/suit3/bible").text
    assert 'name="genders"' in page and 'name="pool_gender"' not in page
    assert client.post("/p/suit3/bible", data=CONCEPT_FORM | {"genders": "men"}).status_code == 200
    p = store.load("suit3")
    assert p.bible.genders == "men" and p.options.subject_pool["gender"] == ["1boy"]
    assert [x.key for x in p.panels] == ["front", "side", "back"]
    client.post("/p/suit3/bible", data=CONCEPT_FORM | {"genders": "both"})
    p = store.load("suit3")
    assert p.options.subject_pool["gender"] == ["1girl", "1boy"] and len(p.panels) == 6


def test_gender_option_is_fixed_once_the_sheet_has_images(client, store, pipeline):
    store.create_concept("suit4", "outfit", [("a.png", png_bytes())])
    pipeline.analyze("suit4")
    pipeline.queue_candidates("suit4", ("panel", "front"), 1)
    assert client.post("/p/suit4/bible", data=CONCEPT_FORM | {"genders": "women"}).status_code == 409
    assert store.load("suit4").bible.genders == "both"


def test_approving_a_view_starts_its_male_panel(client, store, pipeline):
    store.create_concept("suit5", "outfit", [("a.png", png_bytes())])
    pipeline.analyze("suit5")
    (cid,) = pipeline.queue_candidates("suit5", ("panel", "front"), 1)
    pipeline.render_panel("suit5", "front", cid)
    client.post(f"/p/suit5/sheet/front/approve/{cid}")
    queued = {pl.key for pl in store.load("suit5").panels if pl.candidates}
    assert queued == {"front", "side", "back", "front_m"}


def test_failed_male_panels_do_not_block_queueing(client, store, pipeline):
    """Review: regenerating a male panel before its female view was approved left failed candidates behind,
    which then kept it from being queued when the view was approved."""
    store.create_concept("suit6", "outfit", [("a.png", png_bytes())])
    pipeline.analyze("suit6")
    (bad,) = pipeline.queue_candidates("suit6", ("panel", "front_m"), 1)
    pipeline.render_panel("suit6", "front_m", bad)
    assert store.load("suit6").panel("front_m").candidate(bad).status == "failed"
    (cid,) = pipeline.queue_candidates("suit6", ("panel", "front"), 1)
    pipeline.render_panel("suit6", "front", cid)
    client.post(f"/p/suit6/sheet/front/approve/{cid}")
    assert any(c.status == "done" for c in store.load("suit6").panel("front_m").candidates)


def test_continue_queues_every_interaction_view_panel(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2", "action": "continue"})
    p = store.load(name)
    assert [x.key for x in p.panels] == ["view1", "view2"]  # one person -> two: one panel per reference
    assert all(len(x.candidates) == p.options.panel_candidates for x in p.panels)  # both drawn from the start


def test_people_back_to_one_restores_the_rotated_panels(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2"})
    assert [x.key for x in store.load(name).panels] == ["view1", "view2"]
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "1"})
    assert [x.key for x in store.load(name).panels] == ["front", "three_quarter", "side"]


def test_people_cannot_change_once_view_panels_have_images(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2"})
    pipeline.queue_candidates(name, ("panel", "view1"), 1)
    assert client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "3"}).status_code == 409


def test_an_undrawn_old_group_action_gets_view_panels_on_save(client, store, analyzed_concept):
    from chargen.models import Panel
    name = analyzed_concept

    def old_style(p):
        p.bible.people = 2
        p.panels = [Panel(key=k) for k in ("front", "three_quarter", "side")]
    store.update(name, old_style)
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2"})
    assert [x.key for x in store.load(name).panels] == ["view1", "view2"]


def test_generate_renders_portraits_before_the_shots(client, store, pipeline, fake_comfy, analyzed_concept):
    from tests.conftest import anima_runs
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2", "shot_count": "2"})
    p = store.load(name)
    for key in kind_of_keys(p):
        (cid,) = pipeline.queue_candidates(name, ("panel", key), 1)
        pipeline.render_panel(name, key, cid)
        pipeline.approve(name, ("panel", key), cid)
    pipeline.finish_sheet(name)
    order = []
    original = pipeline.render_portraits
    pipeline.render_portraits = lambda *a: (order.append("portraits"), original(*a))[1]
    original_shot = pipeline.render_shot
    pipeline.render_shot = lambda *a: (order.append("shot"), original_shot(*a))[1]
    client.post(f"/p/{name}/shots/generate")
    assert order[0] == "portraits" and order.count("portraits") == 1 and len(anima_runs(fake_comfy)) == 4


def kind_of_keys(p):
    from chargen.kinds import kind_of
    return kind_of(p).panel_keys(p)


# ---------- interactions: cast slots on the bible page (2026-12-05) ----------
def _group(client, name):
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2"})


SLOTS = {"slot_role_0": "Carries the other.", "slot_character_0": "", "slot_share_0": "100",
         "slot_role_1": "rides on the other's back", "slot_character_1": "Rika", "slot_share_1": "40"}


def test_cast_card_offers_castable_characters(client, store, analyzed_concept):
    from tests.test_pipeline_concept import _rika
    _rika(store)
    store.create("Draft", "d.png", png_bytes((64, 64)))  # a character without a finished sheet
    name = analyzed_concept
    assert 'name="slot_role_0"' not in client.get(f"/p/{name}/bible").text  # one person: no cast
    _group(client, name)
    page = client.get(f"/p/{name}/bible").text
    assert 'name="slot_role_0"' in page and 'name="slot_role_1"' in page and 'name="slot_role_2"' not in page
    assert '<option value="Rika"' in page and 'value="Draft"' not in page


def test_cast_save_snapshots_the_character(client, store, analyzed_concept):
    from tests.test_pipeline_concept import _rika
    _rika(store)
    name = analyzed_concept
    _group(client, name)
    assert client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2"} | SLOTS).status_code == 200
    slots = store.load(name).bible.slots
    assert [s.role for s in slots] == ["carries the other", "rides on the other's back"]
    assert slots[0].character is None and (slots[1].character, slots[1].share, slots[1].trigger) == ("Rika", 40,
                                                                                                    "rikachan")
    page = client.get(f"/p/{name}/bible").text
    assert '<option value="Rika" selected' in page and 'value="40"' in page


def test_cast_save_refuses_what_cannot_be_cast(client, store, analyzed_concept):
    from tests.test_pipeline_concept import _rika
    _rika(store)
    store.create("Draft", "d.png", png_bytes((64, 64)))
    name = analyzed_concept
    _group(client, name)
    form = CONCEPT_FORM | {"people": "2"} | SLOTS
    r = client.post(f"/p/{name}/bible", data=form | {"slot_character_1": "Nobody"})
    assert r.status_code == 400 and "Nobody" in r.text
    r = client.post(f"/p/{name}/bible", data=form | {"slot_character_1": "Draft"})
    assert r.status_code == 400 and "Draft has no trigger word" in r.text
    r = client.post(f"/p/{name}/bible", data=form | {"slot_character_0": "Rika"})
    assert r.status_code == 400 and "only one slot" in r.text
    assert store.load(name).bible.slots == [] or not any(s.character for s in store.load(name).bible.slots)


def test_cast_change_re_deals_only_unrendered_shots(client, store, analyzed_concept):
    from chargen.kinds.concept import CONCEPT
    from chargen.models import Candidate
    from tests.test_pipeline_concept import _rika
    _rika(store)
    name = analyzed_concept
    _group(client, name)
    store.update(name, lambda p: p.shots.extend(CONCEPT.generate_shots(p)[:4]))
    store.update(name, lambda p: p.shots[0].candidates.append(Candidate(id="c1", seed=1)))
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2"} | SLOTS | {"slot_share_1": "100"})
    shots = store.load(name).shots
    assert shots[0].cast[1].character is None  # rendered: keeps its cast
    assert all(s.cast[1].character == "Rika" and s.cast[1].role == "rides on the other's back" for s in shots[1:])


# ---------- interactions: view labels on the sheet page (2026-12-05) ----------
def test_sheet_page_labels_view_panels(client, store, analyzed_concept):
    name = analyzed_concept
    _group(client, name)
    page = client.get(f"/p/{name}/sheet").text
    assert 'action="/p/uni/sheet/view2/view"' in page and '<option value="back"' in page
    assert "reference 2, three-quarter view" in page and "turning the camera" not in page


def test_setting_a_panels_view(client, store, analyzed_concept):
    from chargen.models import Candidate
    name = analyzed_concept
    _group(client, name)
    store.update(name, lambda p: setattr(p.bible, "views", []))  # a list cut short is padded
    assert client.post(f"/p/{name}/sheet/view2/view", data={"view": "back"}).status_code == 200
    assert store.load(name).bible.views == ["three_quarter", "back"]
    assert client.post(f"/p/{name}/sheet/view2/view", data={"view": "sideways"}).status_code == 400
    assert client.post(f"/p/{name}/sheet/front/view", data={"view": "back"}).status_code == 404
    store.update(name, lambda p: p.shots.append(__import__("chargen.kinds.concept", fromlist=["CONCEPT"]).CONCEPT
                                                .generate_shots(p)[0]))
    store.update(name, lambda p: p.shots[0].candidates.append(Candidate(id="c1", seed=1)))
    assert client.post(f"/p/{name}/sheet/view1/view", data={"view": "side"}).status_code == 409


def test_an_outfit_reference_list_cut_short_is_padded_with_front_views(client, store):
    from chargen.kinds.concept import rebuild_panels
    store.create_concept("coat", "outfit", [("a.png", png_bytes()), ("b.png", png_bytes())])

    def off(p):
        p.bible.mannequins = False
        rebuild_panels(p)
    store.update("coat", off)
    assert client.post("/p/coat/sheet/view2/view", data={"view": "back"}).status_code == 200
    assert store.load("coat").bible.views == ["front", "back"]


def test_bible_save_bar_explains_view_panels_for_groups(client, store, analyzed_concept):
    name = analyzed_concept
    assert "starts with the front view" in client.get(f"/p/{name}/bible").text
    _group(client, name)
    page = client.get(f"/p/{name}/bible").text
    assert "one mannequin panel per reference" in page and "starts with the front view" not in page


def test_a_character_that_cannot_be_cast_any_more_keeps_its_snapshot(client, store, analyzed_concept):
    import shutil
    from tests.test_pipeline_concept import _rika
    _rika(store)
    name = analyzed_concept
    _group(client, name)
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2"} | SLOTS)
    shutil.rmtree(store.dir("Rika"))
    page = client.get(f"/p/{name}/bible").text
    assert "Rika (cannot be cast now: its shots will fail)" in page
    form = CONCEPT_FORM | {"people": "2", "description": "edited"} | SLOTS | {"slot_share_1": "60"}
    assert client.post(f"/p/{name}/bible", data=form).status_code == 200  # other edits still save
    slot = store.load(name).bible.slots[1]
    assert (slot.character, slot.trigger, slot.share) == ("Rika", "rikachan", 60)


def test_bad_share_is_a_400(client, store, analyzed_concept):
    from tests.test_pipeline_concept import _rika
    _rika(store)
    name = analyzed_concept
    _group(client, name)
    for share in ("abc", "150", "-1"):
        assert client.post(f"/p/{name}/bible",
                           data=CONCEPT_FORM | {"people": "2"} | SLOTS | {"slot_share_1": share}).status_code == 400


def test_first_save_of_an_old_group_project_keeps_its_casts(client, store, analyzed_concept):
    from chargen.kinds.concept import CONCEPT
    name = analyzed_concept
    _group(client, name)
    store.update(name, lambda p: p.shots.extend(CONCEPT.generate_shots(p)[:3]))
    store.update(name, lambda p: setattr(p.bible, "slots", []))  # made before cast slots existed
    before = [s.cast for s in store.load(name).shots]
    blank = {f"slot_{f}_{i}": v for i in (0, 1) for f, v in (("role", ""), ("character", ""), ("share", "100"))}
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "2"} | blank)
    assert [s.cast for s in store.load(name).shots] == before


def test_cast_card_hidden_for_outfits(client, store):
    store.create_concept("suit", "outfit", [("a.png", png_bytes())])
    store.update("suit", lambda p: setattr(p, "stage", __import__("chargen.models", fromlist=["Stage"]).Stage.BIBLE))
    assert 'name="slot_role_0"' not in client.get("/p/suit/bible").text


def test_relabelling_a_view_plans_the_shot_list_again(client, store, analyzed_concept):
    from chargen.kinds.concept import CONCEPT
    name = analyzed_concept
    _group(client, name)
    store.update(name, lambda p: setattr(p.bible, "views", ["three_quarter", "three_quarter"]))
    store.update(name, lambda p: setattr(p, "shots", CONCEPT.generate_shots(p)))
    assert {s.angle for s in store.load(name).shots} == {"three_quarter"}
    client.post(f"/p/{name}/sheet/view2/view", data={"view": "back"})
    assert "back" in {s.angle for s in store.load(name).shots}
    assert "disabled" not in client.get(f"/p/{name}/sheet").text.split('name="view"')[1][:80]


def test_view_dropdown_disabled_once_shots_have_images(client, store, analyzed_concept):
    from chargen.kinds.concept import CONCEPT
    from chargen.models import Candidate
    name = analyzed_concept
    _group(client, name)
    store.update(name, lambda p: setattr(p, "shots", CONCEPT.generate_shots(p)[:1]))
    store.update(name, lambda p: p.shots[0].candidates.append(Candidate(id="c1", seed=1)))
    assert "disabled" in client.get(f"/p/{name}/sheet").text.split('name="view"')[1][:80]


# ---------- interactions: people on the review and shots pages (2026-12-05, Task 18) ----------
def _rendered_hug(pipeline, store, fake_comfy):
    from chargen.models import Person, Stage
    from tests.test_pipeline_concept import _interaction_shot, _rika
    _rika(store)
    rika = Person(gender="1girl", character="Rika", trigger="rikachan", identity=["red hair"])
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy", hair_color="black hair"), rika])
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s002"), 1)
    pipeline.render_shot("hug", "s002", cid)
    store.update("hug", lambda p: setattr(p, "stage", Stage.REVIEW))


def test_review_shows_each_persons_portrait_or_character(client, store, pipeline, fake_comfy):
    from chargen.portraits import portrait_rel
    _rendered_hug(pipeline, store, fake_comfy)
    p = store.load("hug")
    page = client.get("/p/hug/review").text
    assert f'src="/files/hug/{portrait_rel(p, p.shot("s002"), 0)}' in page
    assert 'action="/p/hug/review/s002/person/1/redraw"' in page
    assert 'href="/p/Rika"' in page and '<span class="chip person">Rika</span>' in page and 'action="/p/hug/review/s002/person/2/redraw"' not in page


def test_redraw_person_draws_them_again_and_regenerates(client, store, pipeline, fake_comfy):
    from chargen.portraits import portrait_rel
    _rendered_hug(pipeline, store, fake_comfy)
    old = portrait_rel(store.load("hug"), store.load("hug").shot("s002"), 0)
    assert client.post("/p/hug/review/s002/person/1/redraw").status_code == 200
    p = store.load("hug")
    s = p.shot("s002")
    assert s.cast[0].take == 1 and len(s.candidates) == 1 + p.options.candidates_per_shot
    assert all(c.status == "done" for c in s.candidates)
    new = portrait_rel(p, s, 0)
    assert new != old and store.path("hug", new).exists()
    assert client.post("/p/hug/review/s002/person/2/redraw").status_code == 400  # Rika: her sheet, not a portrait
    assert client.post("/p/hug/review/s002/person/3/redraw").status_code == 404
    assert client.post("/p/hug/review/nope/person/1/redraw").status_code == 404


def test_shots_page_links_cast_characters(client, store, pipeline, fake_comfy):
    _rendered_hug(pipeline, store, fake_comfy)
    page = client.get("/p/hug/shots").text
    assert '<a class="chip" href="/p/Rika">Rika</a>' in page


def test_candidates_made_with_an_earlier_portrait_say_so(client, store, pipeline, fake_comfy):
    from chargen.portraits import portrait_rel
    _rendered_hug(pipeline, store, fake_comfy)
    p = store.load("hug")
    first = p.shot("s002").candidates[0]
    assert first.portraits == [portrait_rel(p, p.shot("s002"), 0)]  # what it was made from
    assert "earlier portrait" not in client.get("/p/hug/review").text
    client.post("/p/hug/review/s002/person/1/redraw")
    page = client.get("/p/hug/review").text
    assert page.count("made with an earlier portrait of person 1") == 1  # the old candidate, not the new ones


def test_redraw_refused_while_the_shot_renders(client, store, pipeline, fake_comfy):
    _rendered_hug(pipeline, store, fake_comfy)
    pipeline.queue_candidates("hug", ("shot", "s002"), 1)  # queued, not rendered yet
    assert client.post("/p/hug/review/s002/person/1/redraw").status_code == 409
    assert store.load("hug").shot("s002").cast[0].take == 0


def test_people_strip_only_on_interaction_shots(client, store, pipeline, fake_comfy):
    from chargen.models import Person
    _rendered_hug(pipeline, store, fake_comfy)
    store.update("hug", lambda p: setattr(p.shot("s002"), "cast", [Person(gender="1boy")]))
    store.update("hug", lambda p: setattr(p.bible, "people", 1))
    assert 'class="people"' not in client.get("/p/hug/review").text


def test_redraw_button_shown_before_the_portrait_exists(client, store, pipeline, fake_comfy):
    from chargen.models import Person
    from tests.test_pipeline_concept import _interaction_shot
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy"), Person()])
    page = client.get("/p/hug/review").text
    assert 'action="/p/hug/review/s002/person/2/redraw"' in page and 'alt="portrait of person' not in page


def test_shots_page_shows_roles(client, store, pipeline, fake_comfy):
    _rendered_hug(pipeline, store, fake_comfy)
    store.update("hug", lambda p: setattr(p.shot("s002").cast[0], "role", "hugs the other"))
    assert "· hugs the other" in client.get("/p/hug/shots").text


def test_cast_rows_take_a_gender(client, store, analyzed_concept):
    name = analyzed_concept
    _group(client, name)
    page = client.get(f"/p/{name}/bible").text
    assert 'name="slot_gender_0"' in page and '<option value="1boy"' in page
    form = CONCEPT_FORM | {"people": "2", "genders": "both"} | SLOTS | {"slot_character_1": "", "slot_gender_0": "1boy",
                                                                         "slot_gender_1": "odd"}
    assert client.post(f"/p/{name}/bible", data=form).status_code == 200
    assert [s.gender for s in store.load(name).bible.slots] == ["1boy", ""]
    assert '<option value="1boy" selected' in client.get(f"/p/{name}/bible").text


def test_reroll_cast_redraws_a_pov_viewer(client, store, concept_with_shots):
    name = concept_with_shots
    store.update(name, lambda p: setattr(p.bible, "camera", "pov"))
    sid = store.load(name).shots[0].id
    viewers = set()
    for _ in range(4):
        assert client.post(f"/p/{name}/shots/{sid}/cast").status_code == 200
        viewers.add(str(store.load(name).shot(sid).viewer))
    assert "None" not in viewers and len(viewers) > 1


def test_review_coverage_lists_viewers_without_a_fill_in(client, store, concept_with_shots):
    from chargen.models import Person
    name = concept_with_shots

    def pov(p):
        from chargen.kinds.concept import rebuild_panels
        p.bible.camera, p.bible.views, p.bible.viewer_body = "pov", ["front", "front"], [True, True]
        rebuild_panels(p)
        for s in p.shots:
            s.viewer = Person(gender="1boy")
    store.update(name, pov)
    page = client.get(f"/p/{name}/review").text
    assert "viewer.gender" in page and 'name="axis" value="viewer.gender"' not in page
    assert 'name="axis" value="cast.hair_color"' in page


# ---------- POV on the bible page ----------
POV_FORM = CONCEPT_FORM | {"camera": "pov", "people": "1", "genders": "both", "viewer_role": "Holds her hand",
                           "viewer_gender": "1boy", "slot_role_0": "takes his hand"}


def _plan(store, name):
    from chargen.kinds.concept import CONCEPT
    store.update(name, lambda p: setattr(p, "shots", CONCEPT.generate_shots(p)))


def test_bible_save_switches_to_pov(client, store, analyzed_concept):
    from chargen.models import CastSlot
    name = analyzed_concept
    assert client.post(f"/p/{name}/bible", data=POV_FORM).status_code == 200
    p = store.load(name)
    assert p.bible.camera == "pov" and p.bible.people == 1
    assert [pl.key for pl in p.panels] == ["view1", "view2"]
    assert p.bible.viewer == CastSlot(role="holds her hand", gender="1boy")
    assert p.bible.cast_slots()[0].role == "takes his hand"


def test_pov_save_redeals_viewers_of_unrendered_shots(client, store, analyzed_concept):
    from chargen.models import Candidate
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    _plan(store, name)
    store.update(name, lambda p: p.shots[0].candidates.append(Candidate(id="c", seed=0, status="done",
                                                                         path="shots/x.png")))
    before = store.load(name).shots
    assert all(s.viewer.gender == "1boy" for s in before)
    client.post(f"/p/{name}/bible", data=POV_FORM | {"viewer_gender": "1girl", "viewer_role": "waves"})
    after = store.load(name).shots
    assert after[0].viewer == before[0].viewer  # rendered: keeps what it shows
    assert all(s.viewer.gender == "1girl" and s.viewer.role == "waves" for s in after[1:])
    client.post(f"/p/{name}/bible", data=POV_FORM | {"viewer_gender": "1girl", "viewer_role": "waves",
                                                     "genders": "women"})
    assert all(s.viewer is not None for s in store.load(name).shots)  # a re-deal keeps dealing viewers


def test_pov_allows_two_people_on_screen(client, store, analyzed_concept):
    name = analyzed_concept
    r = client.post(f"/p/{name}/bible", data=POV_FORM | {"people": "3"})
    assert r.status_code == 400 and "on screen" in r.text
    assert store.load(name).bible.camera == "scene"  # nothing half-saved, and it still loads
    assert client.post(f"/p/{name}/bible", data=POV_FORM | {"people": "2"}).status_code == 200
    assert client.post(f"/p/{name}/bible", data=POV_FORM | {"camera": "nope"}).status_code == 400


def test_camera_is_locked_once_panels_have_images(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    pipeline.queue_candidates(name, ("panel", "view1"), 1)
    assert client.post(f"/p/{name}/bible", data=POV_FORM | {"camera": "scene"}).status_code == 409
    assert client.post(f"/p/{name}/bible", data=POV_FORM).status_code == 200  # the same camera saves


def test_pov_keeps_pov_tags_out_of_the_concept(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM | {"concept_tags": "hug, pov, pov hands"})
    assert store.load(name).bible.tags == ["hug"]


def test_bible_page_shows_camera_and_the_viewer_row(client, store, analyzed_concept):
    name = analyzed_concept
    page = client.get(f"/p/{name}/bible").text
    assert 'name="camera"' in page and 'name="viewer_role"' not in page and "Cast</h2>" not in page
    assert "The concept sheet starts with the front view." in page
    client.post(f"/p/{name}/bible", data=POV_FORM)
    page = client.get(f"/p/{name}/bible").text
    assert "Cast</h2>" in page and "The viewer" in page and 'name="viewer_role" value="holds her hand"' in page
    assert 'name="slot_role_0"' in page and 'name="slot_role_1"' not in page
    assert "The concept sheet draws one mannequin panel per reference." in page
    assert 'value="pov" selected' in page and "pov and pov hands stay in every caption" in page


def test_bible_page_locks_the_camera_once_drawn(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    pipeline.queue_candidates(name, ("panel", "view1"), 1)
    page = client.get(f"/p/{name}/bible").text
    assert '<select name="camera" disabled' in page and '<input type="hidden" name="camera" value="pov">' in page


def test_the_references_as_panels_do_not_lock_the_bible(client, store, pipeline, analyzed_concept):
    from chargen.kinds.concept import rebuild_panels
    name = analyzed_concept

    def off(p):
        p.bible.mannequins = False
        rebuild_panels(p)
    store.update(name, off)
    pipeline.use_references(name)
    assert '<select name="camera" disabled' not in client.get(f"/p/{name}/bible").text
    # camera, people and genders all change: every reference stays its own view panel
    assert client.post(f"/p/{name}/bible", data=POV_FORM | {"people": "2", "slot_role_1": ""}).status_code == 200
    p = store.load(name)
    assert (p.bible.camera, p.bible.people, p.bible.genders) == ("pov", 2, "both")
    assert [pl.approved_path() for pl in p.panels] == p.inputs()


def test_a_viewer_only_change_redraws_only_the_viewers(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM | {"people": "2", "slot_role_1": ""})
    _plan(store, name)
    casts = [s.cast for s in store.load(name).shots]
    client.post(f"/p/{name}/bible", data=POV_FORM | {"people": "2", "slot_role_1": "", "viewer_role": "waves"})
    after = store.load(name).shots
    assert [s.cast for s in after] == casts and all(s.viewer.role == "waves" for s in after)


def test_pov_back_to_scene(client, store, analyzed_concept):
    from chargen.models import CastSlot
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    _plan(store, name)
    assert client.post(f"/p/{name}/bible", data=POV_FORM | {"camera": "scene"}).status_code == 200
    p = store.load(name)
    assert p.bible.camera == "scene" and not any(pl.key.startswith("view") for pl in p.panels)
    assert all(s.viewer is None for s in p.shots)
    assert p.bible.viewer == CastSlot(role="holds her hand", gender="1boy")  # kept, harmless, back with POV


def test_a_refused_people_change_leaves_a_drawn_pov_project_loadable(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    pipeline.queue_candidates(name, ("panel", "view1"), 1)
    assert client.post(f"/p/{name}/bible", data=POV_FORM | {"people": "2"}).status_code == 409
    p = store.load(name)
    assert p.bible.camera == "pov" and p.bible.people == 1


def test_a_three_person_interaction_turns_pov_with_two(client, store, analyzed_concept):
    name = analyzed_concept
    trio = POV_FORM | {"camera": "scene", "people": "3", "slot_role_1": "b", "slot_role_2": "c"}
    assert client.post(f"/p/{name}/bible", data=trio).status_code == 200
    assert client.post(f"/p/{name}/bible", data=trio | {"camera": "pov", "people": "2"}).status_code == 200
    p = store.load(name)
    assert p.bible.people == 2 and [s.role for s in p.bible.slots] == ["takes his hand", "b"]


def test_a_pov_form_without_the_viewer_row_keeps_the_viewer(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    form = {k: v for k, v in POV_FORM.items() if not k.startswith("viewer_")}
    assert client.post(f"/p/{name}/bible", data=form).status_code == 200
    assert store.load(name).bible.viewer.role == "holds her hand"


def test_pov_bible_offers_no_pov_chips(client, store, analyzed_concept):
    name = analyzed_concept
    store.update(name, lambda p: setattr(p.bible, "seen_tags", ["hug", "pov", "pov hands"]))
    assert 'data-add-tag="pov"' in client.get(f"/p/{name}/bible").text  # a scene action may want them
    client.post(f"/p/{name}/bible", data=POV_FORM)
    page = client.get(f"/p/{name}/bible").text
    assert 'data-add-tag="hug"' in page and 'data-add-tag="pov' not in page


def test_pov_shots_have_no_portraits_to_draw_again(client, store, pipeline, concept_with_shots):
    from chargen.models import Candidate
    name = concept_with_shots

    def pov(p):
        from chargen.kinds.concept import rebuild_panels
        p.bible.camera, p.bible.views, p.bible.viewer_body = "pov", ["front", "front"], [True, True]
        rebuild_panels(p)
        s = p.shots[0]
        s.candidates.append(Candidate(id="c", seed=0, status="done", path="shots/x.png"))
    store.update(name, pov)
    sid = store.load(name).shots[0].id
    assert "new person 1" not in client.get(f"/p/{name}/review").text
    r = client.post(f"/p/{name}/review/{sid}/person/1/redraw")
    assert r.status_code == 400 and "words" in r.text and "re-roll" not in r.text


# ---------- POV on the sheet page ----------
def test_pov_sheet_labels_the_viewers_gaze(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    store.update(name, lambda p: setattr(p.bible, "viewer_body", [True]))
    page = client.get(f"/p/{name}/sheet").text
    assert ">looking up at them</option>" in page and ">back view</option>" not in page
    assert "reference 1, eye level" in page
    assert 'name="viewer_body" checked' in page and page.count('name="viewer_body"') == 2  # one per panel


def test_setting_whether_the_viewers_hands_show(client, store, analyzed_concept):
    from chargen.models import Candidate
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    assert client.post(f"/p/{name}/sheet/view2/view", data={"view": "below", "viewer_body": "on"}).status_code == 200
    b = store.load(name).bible
    assert b.viewer_body == [False, True] and b.views[1] == "below"
    client.post(f"/p/{name}/sheet/view2/view", data={"view": "below"})
    assert store.load(name).bible.viewer_body == [False, False]
    _plan(store, name)
    store.update(name, lambda p: p.shots[0].candidates.append(Candidate(id="c1", seed=1)))
    assert client.post(f"/p/{name}/sheet/view1/view", data={"view": "front", "viewer_body": "on"}).status_code == 409


def test_pov_sheet_says_to_regenerate_after_a_change(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=POV_FORM)
    assert "regenerate it" in client.get(f"/p/{name}/sheet").text


def test_a_scene_interaction_has_no_viewer_checkbox(client, store, analyzed_concept):
    name = analyzed_concept
    _group(client, name)
    assert 'name="viewer_body"' not in client.get(f"/p/{name}/sheet").text
    client.post(f"/p/{name}/sheet/view1/view", data={"view": "front", "viewer_body": "on"})
    assert store.load(name).bible.viewer_body == []


def test_shots_and_review_pages_show_the_viewer(client, store, pipeline, concept_with_shots):
    from chargen.models import Person
    name = concept_with_shots

    def pov(p):
        for s in p.shots:
            s.viewer = Person(gender="1boy", skin="light skin", outfit="suit", role="holds her hand")
    store.update(name, pov)
    page = client.get(f"/p/{name}/shots").text
    assert "viewer: a man with light skin, wearing suit" in page and "· holds her hand" in page
    s = store.load(name).shots[0]
    (cid,) = pipeline.queue_candidates(name, ("shot", s.id), 1)
    pipeline.render_shot(name, s.id, cid)
    assert "viewer: a man with light skin, wearing suit" in client.get(f"/p/{name}/review").text


def test_create_with_a_rating(client, store):
    client.post("/projects", data={"name": "hero", "rating": "explicit"},
                files={"image": ("hero.png", png_bytes((64, 64)), "image/png")})
    assert store.load("hero").rating == "explicit"
    r = client.post("/projects", data={"name": "bad", "rating": "spicy"},
                    files={"image": ("b.png", png_bytes((64, 64)), "image/png")})
    assert r.status_code == 400 and not store.dir("bad").exists()


def test_new_project_card_offers_the_ratings(client):
    page = client.get("/").text
    form = page.split('action="/projects"', 1)[1].split("</form>", 1)[0]
    select = form.split('<select name="rating">', 1)[1].split("</select>", 1)[0]
    assert re.findall(r'<option value="([^"]+)"', select) == ["safe", "sensitive", "nsfw", "explicit"]
    assert '<option value="safe" selected>' in select


def test_bible_save_changes_the_rating_and_the_saved_grid_prompts(client, store):
    from chargen.rating import quality
    _create(client)
    store.update("hero", lambda p: setattr(p.grid, "prompts", [quality("safe") + ", 1girl, herochr", "my own"]))
    client.post("/p/hero/bible", data=BIBLE_FORM | {"rating": "nsfw", "action": "save"})
    p = store.load("hero")
    assert p.rating == "nsfw"
    assert p.grid.prompts == [quality("nsfw") + ", 1girl, herochr", "my own"]
    assert client.post("/p/hero/bible", data=BIBLE_FORM | {"rating": "spicy"}).status_code == 400
    assert store.load("hero").rating == "nsfw"  # nothing saved
    assert 'name="rating" value="nsfw" checked' in client.get("/p/hero/bible").text


def test_concept_bible_saves_the_rating(client, store, analyzed_concept):
    name = analyzed_concept
    assert 'name="rating" value="safe" checked' in client.get(f"/p/{name}/bible").text
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"rating": "explicit"})
    assert store.load(name).rating == "explicit"
    assert 'name="rating" value="explicit" checked' in client.get(f"/p/{name}/bible").text


def test_captions_page_says_what_export_adds(client, store):
    _create(client)
    store.update("hero", lambda p: setattr(p, "rating", "explicit"))
    assert '<span class="pill sm mono">explicit</span>' in client.get("/p/hero/captions").text


def test_index_marks_and_blurs_adult_projects(client, store):
    for name, rating in [("a", "safe"), ("b", "sensitive"), ("c", "explicit")]:
        store.create(name, "x.png", png_bytes((8, 8)))
        store.update(name, lambda p, r=rating: setattr(p, "rating", r))
    page = client.get("/").text
    card = lambda n: page.split(f'href="/p/{n}"', 1)[1].split("</a>", 1)[0]
    head = lambda n: page.split(f'href="/p/{n}"', 1)[0].rsplit("<a ", 1)[1]
    assert "pill rating" not in card("a") and "nsfw" not in head("a")
    assert '<span class="pill rating">sensitive</span>' in card("b") and "nsfw" not in head("b")
    assert '<span class="pill rating warn">explicit</span>' in card("c") and "nsfw" in head("c")
    assert 'id="show-nsfw"' in page


def test_a_bible_post_without_a_rating_keeps_it(client, store):
    _create(client)
    store.update("hero", lambda p: setattr(p, "rating", "explicit"))
    client.post("/p/hero/bible", data={k: v for k, v in BIBLE_FORM.items() if k != "rating"})
    assert store.load("hero").rating == "explicit"


def test_a_refused_concept_save_keeps_the_old_rating(client, store, analyzed_concept):
    from chargen.models import Candidate
    from chargen.rating import quality
    name = analyzed_concept
    def setup(p):
        p.panels[0].candidates.append(Candidate(id="c1", seed=1))  # the sheet has images: people is fixed now
        p.grid.prompts = [quality("safe") + ", 2girls"]
    store.update(name, setup)
    r = client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"people": "3", "rating": "nsfw"})
    assert r.status_code == 409
    p = store.load(name)
    assert p.rating == "safe" and p.grid.prompts == [quality("safe") + ", 2girls"]
    assert client.post(f"/p/{name}/bible", data=CONCEPT_FORM | {"rating": "spicy"}).status_code == 400


def test_the_nsfw_toggle_shows_only_with_adult_projects(client, store):
    _create(client)
    assert 'id="show-nsfw"' not in client.get("/").text
    store.update("hero", lambda p: setattr(p, "rating", "nsfw"))
    assert 'id="show-nsfw"' in client.get("/").text


# ---------- adults-only guard: flagged, never edited ----------
def test_minor_tags_are_saved_flagged_and_stop_generation(client, store):
    _create(client)
    form = BIBLE_FORM | {"rating": "explicit", "tags_identity": "loli, green eyes"}
    page = client.post("/p/hero/bible", data=form | {"action": "save"}).text
    p = store.load("hero")
    assert p.rating == "explicit" and "loli" in p.bible.tags_in("identity")  # saved as typed: nothing dropped
    assert 'id="adults-only"' in page and "bible: loli" in page
    client.post("/p/hero/bible", data=form | {"action": "continue"})
    assert store.load("hero").stage == "bible"  # held back on the bible page
    r = client.post("/p/hero/sheet/front/regenerate", data={"notes": ""})
    assert r.status_code == 409 and "adults only" in r.json()["detail"]
    assert not store.load("hero").panel("front").candidates
    client.post("/p/hero/bible", data=form | {"tags_identity": "green eyes", "action": "continue"})
    assert store.load("hero").stage == "sheet"  # removed by the user: generation goes ahead


def test_borderline_tags_only_warn_before_generation(client, store):
    _create(client)
    client.post("/p/hero/bible", data=BIBLE_FORM | {"rating": "nsfw", "alt_outfits": "school uniform\npajamas"})
    page = client.get("/p/hero/bible").text
    assert 'id="borderline"' in page and "school uniform" in page and 'id="adults-only"' not in page
    assert 'id="borderline"' not in client.get("/p/hero/captions").text  # shown where generation starts
    client.post("/p/hero/bible", data=BIBLE_FORM | {"rating": "nsfw", "alt_outfits": "school uniform",
                                                    "action": "continue"})
    assert store.load("hero").stage == "sheet"  # not blocking
    assert store.load("hero").options.alt_outfits == ["school uniform"]  # and never dropped


def test_review_flags_an_image_read_as_a_minor(client, store, fake_comfy):
    _to_shots(client, store)
    store.update("hero", lambda p: setattr(p, "rating", "explicit"))
    fake_comfy.tags = "1girl, solo, child, full body"
    client.post("/p/hero/shots/generate")
    assert "reads as a minor (child)" in client.get("/p/hero/review").text


def test_a_refused_review_fill_adds_no_shot(client, store, fake_comfy):
    from chargen.models import Tag, TagCategory
    _to_shots(client, store)
    client.post("/p/hero/shots/generate")
    before = len(store.load("hero").shots)
    store.update("hero", lambda p: (setattr(p, "rating", "explicit"),
                                    p.bible.tags.append(Tag(name="child", category=TagCategory.OTHER))))
    r = client.post("/p/hero/review/fill", data={"axis": "pose", "value": "sitting"})
    assert r.status_code == 409 and len(store.load("hero").shots) == before
    assert client.post("/p/hero/shots/generate").status_code == 409


def test_review_summary_names_approved_images_read_as_a_minor(client, store, fake_comfy):
    _to_shots(client, store)
    store.update("hero", lambda p: setattr(p, "rating", "explicit"))
    fake_comfy.tags = "1girl, solo, child, full body"
    client.post("/p/hero/shots/generate")
    s = store.load("hero").shot("s001")
    client.post(f"/p/hero/review/s001/pick/{s.candidates[0].id}")
    assert "read as a minor, so the export is refused: s001" in client.get("/p/hero/review").text


# ---------- mannequin options (2026-12-09) ----------
MANNEQUINS_OFF = CONCEPT_FORM | {"mannequin_options": "1"}
MANNEQUINS_ON = MANNEQUINS_OFF | {"mannequins": "on"}


def test_bible_save_turns_the_mannequins_off(client, store, analyzed_concept):
    name = analyzed_concept
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF | {"people": "1"}).status_code == 200
    p = store.load(name)
    assert p.bible.mannequins is False and [x.key for x in p.panels] == ["view1", "view2"]


def test_bible_save_turns_depth_panels_on(client, store, analyzed_concept):
    name = analyzed_concept
    r = client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"depth_panels": "on", "depth_strength": "0.5"})
    assert r.status_code == 200
    b = store.load(name).bible
    assert (b.mannequins, b.depth_panels, b.depth_strength) == (True, True, 0.5)
    client.post(f"/p/{name}/bible", data=MANNEQUINS_ON)  # unticked
    assert store.load(name).bible.depth_panels is False


def test_depth_panels_without_mannequins_are_a_400(client, store, analyzed_concept):
    name = analyzed_concept
    r = client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF | {"depth_panels": "on"})
    assert r.status_code == 400 and "depth-guided panels need the mannequin sheet" in r.text
    assert store.load(name).bible.mannequins is True  # nothing half-saved
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"depth_strength": "1.5"}).status_code == 400


def test_a_form_without_the_mannequin_options_changes_nothing(client, store, analyzed_concept):
    name = analyzed_concept
    store.update(name, lambda p: setattr(p.bible, "depth_panels", True))
    client.post(f"/p/{name}/bible", data=CONCEPT_FORM)  # an old page: no mannequins, no depth_panels box
    b = store.load(name).bible
    assert b.mannequins is True and b.depth_panels is True


def test_mannequin_options_are_fixed_once_the_sheet_has_images(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=MANNEQUINS_ON)
    pipeline.queue_candidates(name, ("panel", "view1"), 1)
    for form in (MANNEQUINS_OFF, MANNEQUINS_ON | {"depth_panels": "on"}):
        r = client.post(f"/p/{name}/bible", data=form)
        assert r.status_code == 409 and "make a new project to change the mannequin options" in r.text
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_ON).status_code == 200  # the same options save


def test_the_references_as_panels_do_not_fix_the_mannequin_options(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF)
    pipeline.use_references(name)
    assert all(x.approved for x in store.load(name).panels)  # the references are the panels
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_ON).status_code == 200
    p = store.load(name)
    assert p.bible.mannequins is True and [x.key for x in p.panels] == ["view1", "view2"]
    assert all(not x.approved and all(c.path not in p.inputs() for c in x.candidates) for x in p.panels)


def test_bible_page_offers_the_mannequin_sheet(client, store, analyzed_concept):
    name = analyzed_concept
    page = client.get(f"/p/{name}/bible").text
    assert 'name="mannequin_options" value="1"' in page
    assert re.search(r'<input type="checkbox" name="mannequins" checked onchange="[^"]*">\s*Mannequin sheet', page)
    assert 'name="depth_panels"' not in page  # one person: rotated panels, no reference per panel
    assert ">drawn on the mannequins" in page and ">Only the approved mannequin panels reach the shots" in page
    client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF)
    page = client.get(f"/p/{name}/bible").text
    assert re.search(r'<input type="checkbox" name="mannequins" onchange="[^"]*">\s*Mannequin sheet', page)
    assert 'name="depth_panels"' not in page  # depth panels need the mannequins
    # the shown texts (the other option's are data-mannequins-on / -off attributes, for app.js)
    assert ">drawn on the mannequins" not in page and ">what every reference shares<" in page
    assert ">Shots copy your references; review flags clothes or looks taken from their people.<" in page
    assert ">Save and use the references &rarr;<" in page and ">Save and generate concept sheet" not in page


def test_depth_panels_are_offered_for_a_group_action(client, store, analyzed_concept):
    name = analyzed_concept
    store.update(name, lambda p: setattr(p.bible, "people", 2))  # before the panels are rebuilt
    page = client.get(f"/p/{name}/bible").text
    assert re.search(r'<input type="checkbox" name="depth_panels">\s*Depth-guided panels', page)
    assert 'name="depth_strength" min="0" max="1" step="0.05" value="0.6"' in page
    client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"depth_panels": "on", "depth_strength": "0.45"})
    page = client.get(f"/p/{name}/bible").text
    assert re.search(r'name="depth_panels" checked>', page) and 'value="0.45"' in page


def test_mannequin_checkboxes_are_locked_once_drawn(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"depth_panels": "on"})
    pipeline.queue_candidates(name, ("panel", "view1"), 1)
    page = client.get(f"/p/{name}/bible").text
    assert '<input type="checkbox" name="mannequins" checked disabled onchange=' in page
    assert '<input type="checkbox" name="depth_panels" checked disabled>' in page
    assert '<input type="hidden" name="mannequins" value="on">' in page
    assert '<input type="hidden" name="depth_panels" value="on">' in page
    assert "fixed: the concept sheet already has images" in page
    form = dict(re.findall(r'<input type="hidden" name="(mannequins|depth_panels|mannequin_options)" value="([^"]*)"',
                           page))
    assert client.post(f"/p/{name}/bible", data=CONCEPT_FORM | form).status_code == 200  # the page posts no change


def _references_sheet(client, name):
    """Mannequins off, then Continue: the references are the approved panels."""
    return client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF | {"action": "continue"})


def test_continue_without_mannequins_approves_the_references(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    queued = []
    original = pipeline.queue_candidates
    pipeline.queue_candidates = lambda *a: queued.append(a) or original(*a)
    r = _references_sheet(client, name)
    assert r.status_code == 200 and str(r.url).endswith(f"/p/{name}/sheet")
    p = store.load(name)
    assert [(x.key, x.approved_path()) for x in p.panels] == [("view1", p.inputs()[0]), ("view2", p.inputs()[1])]
    assert queued == []  # nothing to render


def test_continue_shows_an_unreadable_reference(client, store, analyzed_concept):
    name = analyzed_concept
    p = store.load(name)
    store.path(name, p.inputs()[1]).write_bytes(b"not an image")
    r = _references_sheet(client, name)
    assert r.status_code == 409 and "reference 2 cannot be read" in r.text


def test_sheet_page_in_reference_mode(client, store, analyzed_concept):
    name = analyzed_concept
    _references_sheet(client, name)
    page = client.get(f"/p/{name}/sheet").text
    assert "Your references are the sheet: the shots copy them directly." in page and "mannequin" not in page
    assert 'action="/p/uni/sheet/view2/view"' in page  # the view dropdowns
    assert "regenerate" not in page and "upload replacement" not in page
    assert "2 / 2 approved" in page


def test_reference_panels_cannot_be_regenerated_or_replaced(client, store, analyzed_concept):
    name = analyzed_concept
    _references_sheet(client, name)
    r = client.post(f"/p/{name}/sheet/view1/regenerate", data={"notes": "x"})
    assert r.status_code == 409 and "the references are the panels" in r.text
    r = client.post(f"/p/{name}/sheet/view1/upload", files={"image": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 409
    assert store.load(name).panel("view1").notes == ""


def test_reference_mode_continues_to_the_shot_list(client, store, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF | {"action": "continue", "shot_count": "4"})
    r = client.post(f"/p/{name}/sheet/done")
    assert r.status_code == 200 and str(r.url).endswith(f"/p/{name}/shots")
    p = store.load(name)
    assert len(p.shots) == 4 and p.stage.value == "shotlist"


def test_mannequins_off_after_the_sheet_step_began_approve_the_references(client, store, analyzed_concept):
    name = analyzed_concept
    store.update(name, lambda p: setattr(p, "stage", __import__("chargen.models", fromlist=["Stage"]).Stage.SHEET))
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF).status_code == 200  # nothing was drawn yet
    assert all(x.approved_path() for x in store.load(name).panels)


# ---------- review of Batch D ----------
def _shotlist_from_references(client, name):
    """Mannequins off, Continue, then Continue to the shot list: a planned shot list, nothing rendered."""
    _references_sheet(client, name)
    assert client.post(f"/p/{name}/sheet/done").status_code == 200


def test_mannequins_back_on_at_the_shot_list_return_to_the_sheet(client, store, analyzed_concept):
    name = analyzed_concept
    _shotlist_from_references(client, name)
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_ON).status_code == 200
    p = store.load(name)
    assert p.bible.mannequins is True and p.stage.value == "sheet"
    assert p.shots == []  # planned again when the mannequin sheet is finished


def test_mannequin_options_are_fixed_once_shots_have_images(client, store, analyzed_concept):
    from chargen.models import Candidate
    name = analyzed_concept
    _shotlist_from_references(client, name)
    store.update(name, lambda p: p.shots[0].candidates.append(Candidate(id="c1", seed=1, status="done",
                                                                        path="shots/x.png")))
    r = client.post(f"/p/{name}/bible", data=MANNEQUINS_ON)
    assert r.status_code == 409 and "shots already have images: make a new project to change the mannequin" in r.text
    p = store.load(name)
    assert p.bible.mannequins is False and p.stage.value == "shotlist"
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF).status_code == 200  # the same options save


def test_continue_with_the_mannequins_back_on_draws_the_sheet(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    _references_sheet(client, name)
    queued = []
    original = pipeline.queue_candidates
    pipeline.queue_candidates = lambda *a: queued.append(a[1]) or original(*a)
    r = client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"action": "continue"})
    assert r.status_code == 200 and str(r.url).endswith(f"/p/{name}/sheet")
    assert queued == [("panel", "view1"), ("panel", "view2")]
    queued.clear()
    client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"action": "continue"})  # the panels have candidates
    assert queued == []


def test_depth_without_mannequins_is_a_plain_400(client, analyzed_concept):
    r = client.post(f"/p/{analyzed_concept}/bible", data=MANNEQUINS_OFF | {"depth_panels": "on"})
    assert r.status_code == 400 and "validation error" not in r.text and "pydantic" not in r.text


def test_depth_strength_hint_once_drawn(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"depth_panels": "on"})
    pipeline.queue_candidates(name, ("panel", "view1"), 1)
    page = client.get(f"/p/{name}/bible").text
    assert "applies to panels drawn from now on" in page
    assert 'name="depth_strength" min="0" max="1" step="0.05" value="0.6" class="mono" style="width: 6em">' in page


def test_depth_strength_is_disabled_when_drawn_without_depth(client, store, pipeline, analyzed_concept):
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=MANNEQUINS_ON)
    pipeline.queue_candidates(name, ("panel", "view1"), 1)
    page = client.get(f"/p/{name}/bible").text
    assert re.search(r'name="depth_strength"[^>]* disabled>', page)


def test_continue_with_an_unreadable_reference_saves_nothing(client, store, analyzed_concept):
    name = analyzed_concept
    p = store.load(name)
    store.path(name, p.inputs()[1]).write_bytes(b"not an image")
    r = _references_sheet(client, name)
    assert r.status_code == 409 and "reference 2 cannot be read" in r.text
    p = store.load(name)
    assert p.stage.value == "bible" and p.bible.mannequins is True  # nothing saved


def test_a_save_that_cannot_use_the_references_says_it_was_saved(client, store, analyzed_concept):
    name = analyzed_concept
    _references_sheet(client, name)
    p = store.load(name)
    store.path(name, p.inputs()[1]).write_bytes(b"not an image")
    r = client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF | {"description": "a long hug"})
    assert r.status_code == 409 and "the bible was saved" in r.text
    assert store.load(name).bible.description == "a long hug"


def test_bible_texts_follow_the_mannequin_box(client, analyzed_concept):
    page = client.get(f"/p/{analyzed_concept}/bible").text
    assert 'data-mannequins-off="Save and use the references →"' in page
    assert 'data-mannequins-on="Save and generate concept sheet →"' in page
    assert 'data-mannequins-off="what every reference shares"' in page
    assert 'data-mannequins-off="Shots copy your references; review flags clothes or looks taken from their people."' in page


def test_reference_panels_have_no_approve_button(client, analyzed_concept):
    name = analyzed_concept
    _references_sheet(client, name)
    page = client.get(f"/p/{name}/sheet").text
    assert f"/p/{name}/sheet/view1/approve/" not in page and "<button" not in page.split('class="cands"')[1].split("</div>")[0]


# ---------- final review of feat/mannequin-options ----------
def _reference_shot_rendered(client, store, name):
    """Mannequins off, the shot list planned, and one shot with an image."""
    from chargen.models import Candidate
    _shotlist_from_references(client, name)
    store.update(name, lambda p: p.shots[0].candidates.append(Candidate(id="c1", seed=1, status="done",
                                                                        path="shots/x.png")))


def test_camera_and_people_are_fixed_once_reference_shots_have_images(client, store, analyzed_concept):
    # captions take "pov" from the bible's camera: a rendered shot would be captioned for the other camera
    name = analyzed_concept
    _reference_shot_rendered(client, store, name)
    for change in ({"camera": "pov"}, {"people": "3"}):
        r = client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF | change)
        assert r.status_code == 409 and "shots already have images: make a new project to change" in r.text
    b = store.load(name).bible
    assert (b.camera, b.people) == ("scene", 2)
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_OFF).status_code == 200  # the same values save


def test_bible_page_locks_the_camera_once_reference_shots_have_images(client, store, analyzed_concept):
    name = analyzed_concept
    _reference_shot_rendered(client, store, name)
    page = client.get(f"/p/{name}/bible").text
    assert '<select name="camera" disabled' in page and '<input type="hidden" name="camera" value="scene">' in page
    assert "fixed: shots already have images" in page
    assert re.search(r'<input type="checkbox" name="mannequins" disabled onchange=', page)
    form = dict(re.findall(r'<input type="hidden" name="(camera|mannequin_options)" value="([^"]*)"', page))
    assert client.post(f"/p/{name}/bible", data=CONCEPT_FORM | form).status_code == 200  # the page posts no change


def test_failed_panel_renders_do_not_fix_the_bible(client, store, pipeline, analyzed_concept):
    # e.g. depth panels ticked while chargen runs, and the ControlNet is missing: every panel fails
    name = analyzed_concept
    client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"depth_panels": "on"})
    pipeline.queue_candidates(name, ("panel", "view1"), 1)

    def fail(p):
        for c in p.panel("view1").candidates:
            c.status, c.error = "failed", "missing model"
    store.update(name, fail)
    assert "fixed: the concept sheet" not in client.get(f"/p/{name}/bible").text
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_ON).status_code == 200  # depth unticked
    assert store.load(name).bible.depth_panels is False
    assert client.post(f"/p/{name}/bible", data=MANNEQUINS_ON | {"camera": "pov"}).status_code == 200


def test_review_page_hides_imported_items_and_refuses_regenerating_them(client, store):
    from tests.test_pipeline import _imported
    _create(client)
    store.update("hero", lambda p: p.shots.append(_imported()))
    assert 'data-shot="i001"' not in client.get("/p/hero/review").text
    assert client.post("/p/hero/review/i001/regenerate").status_code == 400


def test_shots_page_hides_imported_items_and_refuses_deleting_them(client, store):
    from tests.test_pipeline import _imported
    _create(client)
    store.update("hero", lambda p: p.shots.append(_imported()))
    assert "i001" not in client.get("/p/hero/shots").text
    assert client.post("/p/hero/shots/i001/delete").status_code == 400
    assert store.load("hero").shot("i001").imported


def test_sheet_done_on_a_concept_import_goes_to_the_dataset_page(client, store):
    from chargen.models import Candidate, Stage
    store.create_import("ci", "outfit", [("a.png", png_bytes((64, 64)))])

    def approve_all(p):
        p.stage = Stage.SHEET
        for panel in p.panels:
            panel.candidates = [Candidate(id="c1", seed=0, status="done", path="import/i001.png")]
            panel.approved = "c1"
    store.update("ci", approve_all)
    r = client.post("/p/ci/sheet/done", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/ci/dataset"


def _import(client, n=3, kind="character"):
    files = [("image", (f"{i}.png", png_bytes((64, 64), color=(i, i, i)), "image/png")) for i in range(n)]
    return client.post("/projects", data={"name": "ds", "kind": kind, "source": "import"}, files=files,
                       follow_redirects=False)


def test_create_import_project(client, store):
    r = _import(client)
    assert r.status_code == 303 and r.headers["location"] == "/p/ds/bible"
    p = store.load("ds")
    assert p.source == "import" and len(p.shots) == 3
    assert p.input_images and p.stage == "bible"  # tagged, references picked, analyzed (inline worker)
    assert "/files/ds/import/i001.png" in client.get("/").text  # the card shows an imported image


def test_create_import_refuses_nothing_usable_and_too_many_files(client, store, monkeypatch):
    files = [("image", ("x.txt", b"nope", "text/plain"))]
    r = client.post("/projects", data={"name": "ds", "source": "import"}, files=files)
    assert r.status_code == 400 and "none of the files" in r.text
    monkeypatch.setattr("chargen.web.app.MAX_IMPORT", 2)
    assert _import(client, n=3).status_code == 400
    assert client.post("/projects", data={"name": "ds", "source": "folder"},
                       files=[("image", ("a.png", png_bytes((8, 8)), "image/png"))]).status_code == 400


def test_bible_continue_on_a_character_import_goes_to_the_dataset_page(client, store, fake_comfy):
    from tests.conftest import render_runs
    _import(client)
    r = client.post("/p/ds/bible", data=BIBLE_FORM | {"action": "continue"}, follow_redirects=False)
    assert r.headers["location"] == "/p/ds/dataset"
    assert store.load("ds").stage == "review" and render_runs(fake_comfy) == []  # nothing rendered


def test_new_project_form_offers_import(client):
    page = client.get("/").text
    assert 'name="source" value="import"' in page


def test_import_card_and_bible_page_before_the_jobs_ran(store, pipeline, fake_comfy):
    worker = QueueWorker()
    c = TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))
    files = [("image", ("a.png", png_bytes((64, 64)), "image/png")), ("image", ("x.txt", b"no", "text/plain"))]
    c.post("/projects", data={"name": "ds", "source": "import"}, files=files)
    assert [fn.__name__ for fn, _ in worker.jobs] == ["tag_imports", "analyze"]
    assert "/files/ds/import/i001.png" in c.get("/").text  # no reference yet: the first imported image
    page = c.get("/p/ds/bible").text
    assert "Reading the imported images" in page and "x.txt: not a readable image" in page


def test_analyze_retry_on_an_import_reads_the_images_first(store, pipeline, fake_comfy):
    worker = QueueWorker()
    c = TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))
    store.create_import("ds", "character", [("a.png", png_bytes((64, 64)))])
    store.update("ds", lambda p: setattr(p, "analyze_error", "cancelled - analyze again"))
    c.post("/p/ds/analyze")
    assert [fn.__name__ for fn, _ in worker.jobs] == ["tag_imports", "analyze"]


def test_imported_character_bible_page_shows_its_references(client, store):
    _import(client)
    page = client.get("/p/ds/bible").text
    assert "/files/ds/import/i001.png" in page and "Save and go to the dataset" in page
    assert "Source illustration" not in page and 'src="/files/ds/"' not in page


def test_imported_character_bible_page_hides_what_an_import_does_not_use(client, store):
    _import(client)
    page = client.get("/p/ds/bible").text
    assert "from the imported images" in page and "from the illustration" not in page
    assert 'name="shot_count"' not in page and 'name="include_sheet"' not in page  # top-up plans the shots
    assert 'name="seed"' in page
    before = store.load("ds").options
    form = {k: v for k, v in BIBLE_FORM.items() if k not in ("shot_count", "include_sheet")}
    assert client.post("/p/ds/bible", data=form | {"action": "save"}, follow_redirects=False).status_code == 303
    after = store.load("ds").options
    assert (after.shot_count, after.include_sheet) == (before.shot_count, before.include_sheet)


def test_concept_import_through_bible_continue(client, store, fake_comfy):
    from tests.conftest import CONCEPT_ANALYSIS
    fake_comfy.llm.analysis = CONCEPT_ANALYSIS
    _import(client, n=2, kind="outfit")
    p = store.load("ds")
    assert p.kind == "concept" and p.stage == "bible" and len(p.inputs()) == 2
    form = {"trigger": "dscpt", "description": "a uniform", "tags": "sailor collar", "people": "1",
            "genders": "both", "style_mode": "varied", "shot_count": "10", "caption_format": "multi",
            "rating": "safe", "action": "continue"}
    assert 'name="shot_count"' not in client.get("/p/ds/bible").text  # top-up plans an import's shots
    before = p.options.shot_count
    r = client.post("/p/ds/bible", data=form, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/ds/sheet"
    p = store.load("ds")
    assert p.stage == "sheet" and [s.id for s in p.shots] == ["i001", "i002"]
    assert p.options.shot_count == before


def test_stepper_has_a_dataset_step_and_hides_unused_steps(client, store):
    _create(client)
    nav = client.get("/p/hero/bible").text
    assert 'href="/p/hero/dataset"' in nav and 'href="/p/hero/sheet"' in nav
    _import(client)
    nav = client.get("/p/ds/bible").text
    assert 'href="/p/ds/dataset"' in nav and 'href="/p/ds/sheet"' not in nav and 'href="/p/ds/shots"' not in nav
    store.update("ds", lambda p: setattr(p, "stage", "review"))
    assert client.get("/p/ds", follow_redirects=False).headers["location"] == "/p/ds/dataset"
