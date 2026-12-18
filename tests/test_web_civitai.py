import re

import pytest

from chargen import civitai
from chargen.models import CivitaiFields, SourceLora, Tag
from tests.test_pipeline_civitai import files, hero  # noqa: F401  (fixture)
from tests.test_web import client  # noqa: F401  (fixture)

FORM = {"name": "Snow Hero", "version": "v2", "tags": "Character, anime, anime, ", "trigger_words": "herochr",
        "description": "Hello <script>\n\n- one", "strength": "0.8", "mature": "1", "image": ["t2"]}
URL = "/p/hero/civitai"


def test_page_shows_suggestions_and_saves_nothing(client, store, hero):
    page = client.get(URL).text
    assert 'value="herochr"' in page and "Anima" in page and page.count('name="image"') == 3
    assert len(re.findall(r'name="image"[^>]* checked', page)) == 2  # not the row without the trigger
    assert store.load("hero").civitai.fields is None


def test_save_keeps_the_fields(client, store, hero):
    r = client.post(URL, data=FORM | {"action": "save"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == URL
    c = store.load("hero").civitai
    assert c.fields == CivitaiFields(name="Snow Hero", version="v2", tags=["character", "anime"], strength=0.8,
                                     trigger_words=["herochr"], description="Hello <script>\n\n- one", mature=True)
    assert c.images == ["t2"] and c.prepared == ""
    page = client.get(URL).text
    assert "<p>Hello &lt;script&gt;</p><ul><li>one</li></ul>" in page and "Hello <script>" not in page


def test_prepare_saves_and_links_the_files(client, store, hero):
    client.post(URL, data=FORM | {"action": "prepare"})
    assert files(store) == ["01.png", "herochr.safetensors"]
    page = client.get(URL).text
    assert "/files/hero/civitai/01.png" in page and "/files/hero/civitai/herochr.safetensors" in page
    assert "Out of date" not in page
    assert client.get("/files/hero/civitai/herochr.safetensors").status_code == 200
    client.post(URL, data=FORM | {"name": "Other", "action": "save"})
    assert "Out of date" in client.get(URL).text


def test_reset_goes_back_to_the_suggestions(client, store, hero):
    client.post(URL, data=FORM | {"action": "save"})
    client.post(URL, data={"action": "reset", "strength": "half-typed"})
    assert store.load("hero").civitai.fields is None and store.load("hero").civitai.images is None


@pytest.mark.parametrize("change", [{"name": " "}, {"strength": "x"}, {"strength": "3"}, {"image": ["nope"]},
                                    {"action": "publish"}])
def test_bad_input_changes_nothing(client, store, hero, change):
    assert client.post(URL, data=FORM | {"action": "save"} | change).status_code == 400
    assert store.load("hero").civitai.fields is None


def test_without_a_chosen_epoch_the_page_says_so(client, store, hero):
    store.update("hero", lambda p: setattr(p, "lora", None))
    page = client.get(URL)
    assert page.status_code == 200 and "no epoch chosen" in page.text and 'name="description"' not in page.text
    assert client.post(URL, data=FORM | {"action": "save"}).status_code == 409


def test_a_blocked_project_prepares_nothing(client, store, hero):
    def apply(p):
        p.rating = "nsfw"
        p.bible.tags.append(Tag(name="loli", category="other"))
    store.update("hero", apply)
    r = client.post(URL, data=FORM | {"action": "prepare"})
    assert "adults only" in r.text and not (store.dir("hero") / "civitai").exists()
    assert store.load("hero").civitai.fields.name == "Snow Hero"  # saved, so the text can be fixed here


def test_prepare_is_disabled_while_refused(client, store, hero):
    assert 'value="prepare" disabled' not in client.get(URL).text
    store.update("hero", lambda p: setattr(p.training, "status", "running"))
    page = client.get(URL).text
    assert 'value="prepare" disabled' in page and "training is queued or running" in page


def test_fields_for_another_training_are_pointed_out(client, store, hero):
    client.post(URL, data=FORM | {"trigger_words": "oldchr", "action": "save"})
    page = client.get(URL).text
    assert "the LoRA was trained with" in page and "strength chosen on the Test page" in page


def test_shared_images_reminder(client, store, hero):
    assert "may share" not in client.get(URL).text
    store.update("hero", lambda p: setattr(p, "source", "import"))
    assert "may share" in client.get(URL).text


def test_test_page_links_to_it(client, store, hero):
    assert f'href="{URL}"' in client.get("/p/hero/test").text
    store.update("hero", lambda p: setattr(p, "lora", None))
    assert f'href="{URL}"' not in client.get("/p/hero/test").text


# ---------- findings of the review ----------
def _untouched(client) -> dict:
    """The form as a browser sends it when nothing was typed."""
    import html
    page = client.get(URL).text
    value = lambda n: html.unescape(re.search(rf'name="{n}"[^>]*? value="([^"]*)"', page).group(1))
    text = lambda n: html.unescape(
        re.search(rf'<textarea[^>]*name="{n}"[^>]*>(.*?)</textarea>', page, re.S).group(1)).replace("\n", "\r\n")
    data = {n: value(n) for n in ("name", "version", "tags", "trigger_words", "strength", "min_strength", "max_strength",
                                  "epochs", "steps")}
    return data | {"description": text("description"), "notes": text("notes"), "image": re.findall(r'value="(t\d)" checked', page)}


def test_untouched_suggestions_are_not_frozen(client, store, hero):
    client.post(URL, data=_untouched(client) | {"action": "prepare"})
    c = store.load("hero").civitai
    assert c.fields is None and c.images is None and c.prepared

    def retrained(p):
        p.lora.backend, p.lora.model = "moss", "hassakuMoss2.safetensors"
    store.update("hero", retrained)
    page = client.get(URL).text
    assert "LoRA for MOSS Image" in page and "LoRA for Anima" not in page


def test_fields_saved_for_another_epoch_are_pointed_out(client, store, hero):
    client.post(URL, data=FORM | {"strength": "0.9", "action": "save"})
    assert "another training or epoch" not in client.get(URL).text
    store.update("hero", lambda p: setattr(p.lora, "epoch", "final"))
    assert "another training or epoch" in client.get(URL).text


def test_mature_is_pointed_out_when_the_rating_was_raised(client, store, hero):
    data = {k: v for k, v in FORM.items() if k != "mature"}
    client.post(URL, data=data | {"action": "save"})
    assert "not marked as mature" not in client.get(URL).text
    store.update("hero", lambda p: setattr(p, "rating", "explicit"))
    assert "not marked as mature" in client.get(URL).text
    assert store.load("hero").civitai.fields.mature is False  # flagged, never changed


def test_prepared_files_are_not_offered_while_refused(client, store, hero):
    client.post(URL, data=FORM | {"action": "prepare"})
    assert "/files/hero/civitai/01.png" in client.get(URL).text

    def apply(p):
        p.rating = "nsfw"
        p.bible.tags.append(Tag(name="loli", category="other"))
    store.update("hero", apply)
    assert "/files/hero/civitai/01.png" not in client.get(URL).text


def test_a_trigger_with_a_comma_stays_whole(client, store, hero):
    store.update("hero", lambda p: setattr(p.lora, "trigger", "snow, hero"))
    client.post(URL, data=FORM | {"trigger_words": "snow, hero, red coat", "action": "save"})
    assert store.load("hero").civitai.fields.trigger_words == ["snow, hero", "red coat"]


def test_the_page_says_what_the_lora_file_contains(client, hero):
    client.post(URL, data=FORM | {"action": "prepare"})
    assert "training tags" in client.get(URL).text


# ---------- draft upload ----------
UPLOAD = URL + "/upload"


@pytest.fixture
def site(pipeline, monkeypatch):
    from tests.test_civitai_api import FakeSite
    site = FakeSite(chunk=1000)
    monkeypatch.setenv("CIVITAI_API_KEY", "top-secret-key")
    monkeypatch.setattr(pipeline, "civitai_client", lambda key, host: site.client(host))
    return site


def _section(client) -> str:
    page = client.get(URL).text
    return page[page.index('id="upload"'):] if 'id="upload"' in page else ""


def test_upload_is_offered_once_files_are_prepared(client, store, hero, site):
    assert _section(client) == ""
    client.post(URL, data=FORM | {"action": "prepare"})
    section = _section(client)
    assert "Upload as draft" in section and "confirm(" in section and " disabled" not in section
    assert "top-secret-key" not in client.get(URL).text


def test_upload_runs_and_links_the_draft(client, store, hero, site, pipeline):
    client.post(URL, data=FORM | {"action": "prepare"})
    client.post(UPLOAD, data={"mode": "continue"})
    if store.load("hero").civitai.upload.status == "queued":  # the test worker does not run jobs by itself
        assert "every 3s" in _section(client)
        pipeline.upload_civitai("hero")
    u = store.load("hero").civitai.upload
    assert u.status == "done" and f"https://{u.host}/models/{u.model_id}/wizard" in _section(client)


def test_a_failed_upload_says_why_and_can_be_continued(client, store, hero, site):
    client.post(URL, data=FORM | {"action": "prepare"})

    def failed(p):
        u = p.civitai.upload
        u.status, u.error, u.model_id, u.host, u.lora = "failed", "<b>no</b>", 5, "civitai.com", civitai.lora_id(p)
    store.update("hero", failed)
    section = _section(client)
    assert "&lt;b&gt;no" in section and "Continue" in section and "Add as new version" in section


def test_a_refused_upload_is_explained(client, store, hero, site):
    client.post(URL, data=FORM | {"action": "save"})
    assert "prepare the files first" in client.post(UPLOAD, data={"mode": "continue"}).text
    assert site.requests == []


def test_without_a_key_the_page_says_where_it_goes(client, store, hero):
    client.post(URL, data=FORM | {"action": "prepare"})
    section = _section(client)
    assert "CIVITAI_API_KEY=" in section and " disabled" in section


def test_sensitive_links_the_red_upload_form(client, store, hero):
    assert "https://civitai.com/models/create" in client.get(URL).text
    store.update("hero", lambda p: setattr(p, "rating", "sensitive"))
    page = client.get(URL).text
    assert "https://civitai.red/models/create" in page and "https://civitai.com/models/create" not in page


def test_a_quote_in_the_name_does_not_break_out_of_the_question(client, store, hero, site):
    client.post(URL, data=FORM | {"name": "x');alert(1)//\"'>", "action": "prepare"})
    attr = re.search(r"onsubmit='([^']*)'", _section(client)).group(1)
    assert attr.startswith("return confirm(") and attr.endswith(")") and "\\u0027);alert(1)" in attr


def test_cancel_drops_only_the_upload(store, pipeline, fake_comfy, hero, site):
    from fastapi.testclient import TestClient
    from chargen.web.app import create_app
    from chargen.worker import Worker
    uploads = Worker(cleanup=pipeline.cancelled)  # never started: the job stays queued
    client = TestClient(create_app(store, pipeline, Worker(), fake_comfy, problems=[], uploads=uploads))
    client.post(URL, data=FORM | {"action": "prepare"})
    client.post(UPLOAD, data={"mode": "continue"})
    uploads.submit("hero: other", print, "hero")
    assert "every 3s" in _section(client) and "Waiting" in _section(client)
    assert "already queued" in client.post(UPLOAD, data={"mode": "continue"}).text
    client.post(UPLOAD + "/cancel")
    assert [j.label for j in uploads.jobs()] == ["hero: other"]
    assert store.load("hero").civitai.upload.status == "cancelled" and "Try again" in _section(client)


def test_cancel_frees_an_upload_without_a_job(store, pipeline, fake_comfy, hero, site):
    """Its end could not be written: nothing else would end it before a restart."""
    from fastapi.testclient import TestClient
    from chargen.web.app import create_app
    from chargen.worker import Worker
    client = TestClient(create_app(store, pipeline, Worker(), fake_comfy, problems=[], uploads=Worker()))
    client.post(URL, data=FORM | {"action": "prepare"})
    store.update("hero", lambda p: setattr(p.civitai.upload, "status", "running"))
    client.post(UPLOAD + "/cancel")
    assert store.load("hero").civitai.upload.status == "cancelled"


def test_the_question_names_what_may_exist_already(client, store, hero, site):
    client.post(URL, data=FORM | {"action": "prepare"})
    assert 'name="looked"' not in _section(client)

    def lost(p):
        u = p.civitai.upload
        u.status, u.error, u.pending, u.host = "failed", "no answer", "model", "civitai.red"
    store.update("hero", lost)
    section = _section(client)
    assert 'name="looked" value="1"' in section and "There may already be a model" in section
    client.post(UPLOAD, data={"mode": "continue", "looked": "1"})
    assert store.load("hero").civitai.upload.status in ("queued", "running", "done")


def test_the_question_says_when_an_adult_lora_is_not_marked(client, store, hero, site):
    client.post(URL, data={k: v for k, v in FORM.items() if k != "mature"} | {"action": "prepare"})
    assert "NOT marked as mature" not in _section(client)
    store.update("hero", lambda p: setattr(p, "rating", "explicit"))
    assert "NOT marked as mature" in _section(client)


def test_the_page_names_what_only_the_user_can_answer(client, store, hero, site):
    client.post(URL, data=FORM | {"action": "prepare"})
    assert "commercial use" in _section(client) and "real person" in _section(client)


def test_the_version_fields_are_saved_and_can_be_empty(client, store, hero):
    assert 'id="civ-epochs" name="epochs" type="number" min="0" max="100000" value="2"' in client.get(URL).text
    client.post(URL, data=FORM | {"epochs": "8", "steps": "3520", "min_strength": "0.6", "max_strength": "1",
                                  "notes": "- sharper\r\n- <b>", "action": "save"})
    f = store.load("hero").civitai.fields
    assert (f.epochs, f.steps, f.min_strength, f.max_strength, f.notes) == (8, 3520, 0.6, 1.0, "- sharper\n- <b>")
    assert "<li>sharper</li><li>&lt;b&gt;</li>" in client.get(URL).text
    client.post(URL, data=FORM | {"epochs": "", "steps": " ", "min_strength": "", "max_strength": "", "action": "save"})
    f = store.load("hero").civitai.fields
    assert (f.epochs, f.steps, f.min_strength, f.max_strength, f.notes) == (None, None, None, None, "")


def test_a_range_without_the_recommended_strength_is_refused(client, store, hero):
    r = client.post(URL, data=FORM | {"min_strength": "0.9", "action": "save"})
    assert r.status_code == 400 and "recommended strength" in r.text
    assert client.post(URL, data=FORM | {"steps": "many", "action": "save"}).status_code == 400
    assert store.load("hero").civitai.fields is None


def test_the_question_says_when_the_fields_are_for_another_epoch(client, store, hero, site):
    client.post(URL, data=FORM | {"action": "prepare"})
    assert "written for another training or epoch" not in _section(client)
    store.update("hero", lambda p: setattr(p.civitai, "saved_for", "r0/final"))
    assert "written for another training or epoch" in _section(client)
