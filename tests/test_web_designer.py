"""The character designer's pages: everything that can be changed by hand, refusals, files, deleting."""
import re

import pytest
from fastapi.testclient import TestClient

from chargen.designs import DesignLora
from chargen.lora_catalog import Correction, entry_id
from chargen.web.app import create_app
from chargen.worker import Worker
from tests.test_designer import ANIMA, HAT, HOOD, WAI, designer, draw, mira, root  # noqa: F401  (fixtures)

HX = {"HX-Request": "true"}


@pytest.fixture
def worker():
    return Worker()  # not started: jobs stay pending


@pytest.fixture
def client(store, pipeline, worker, fake_comfy, designer):  # noqa: F811
    return TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))


def post(client, url, status=303, **data):
    r = client.post(f"/designer/mira/{url}", data=data, follow_redirects=False)
    assert r.status_code == status, r.text[:300]
    return r


def tags(designer):  # noqa: F811
    return [(t.tag, t.by) for t in mira(designer).traits]


# ---------- the list ----------
def test_create_and_list(client, designer):
    r = client.post("/designer", data={"name": "Nova", "rating": "nsfw"}, follow_redirects=False)
    assert r.headers["location"] == "/designer/Nova"
    page = client.get("/designer").text
    assert 'href="/designer/Nova"' in page and "project-card nsfw" in page and 'href="/designer/loras"' in page
    assert designer.store.load("Nova").rating == "nsfw" and designer.store.load("Nova").version == 1


@pytest.mark.parametrize("name, rating, status", [("nova", "safe", 409), ("loras", "safe", 409), ("Loras", "safe", 409),
                                                  ("../x", "safe", 400), ("ok", "teen", 400)])
def test_refused_names(client, name, rating, status):
    client.post("/designer", data={"name": "Nova"})
    assert client.post("/designer", data={"name": name, "rating": rating}).status_code == status


def test_a_damaged_design_can_be_deleted(client, designer):
    (designer.store.root / "bad.json").write_text("{", encoding="utf-8")
    assert "could not be read" in client.get("/designer").text and client.get("/designer/bad").status_code == 404
    assert client.post("/designer/bad/delete", data={"confirm": "bad"}, follow_redirects=False).status_code == 303
    assert designer.store.names() == ["mira"]


# ---------- changes ----------
def test_traits(client, designer):
    post(client, "traits", group="outfit", tag="Black_Boots, red scarf")
    assert tags(designer)[2:] == [("black boots", "user"), ("red scarf", "user")]
    post(client, "traits/unlock", tag="red scarf")
    assert tags(designer)[3] == ("red scarf", "chat")
    post(client, "traits/lock", tag="red scarf")
    post(client, "traits/remove", tag="black boots")
    assert tags(designer)[2:] == [("red scarf", "user")]
    post(client, "traits", group="outfit", tag="  ")  # nothing typed
    assert len(tags(designer)) == 3


def test_a_refused_change_is_a_conflict_with_the_reason(client, designer):
    before = mira(designer)
    r = post(client, "traits", 409, group="face", tag="smile, red hair")
    assert "red hair is already in the design" in r.text and mira(designer) == before  # all or nothing
    post(client, "traits", 400, group="hats", tag="hat")
    assert "tag" in post(client, "traits", 409, group="face", tag="x" * 200).text
    assert "not in the design" in post(client, "traits/remove", 409, tag="hat").text
    post(client, "traits/paint", 404, tag="hat")


def test_html_in_what_the_user_types(client, designer):
    post(client, "traits", group="face", tag="<b>x</b>")
    post(client, "settings", rating="safe", subject="1girl", scene="</textarea><script>", description="\"><i>")
    page = client.get("/designer/mira").text
    assert "&lt;b&gt;x" in page and "<b>x" not in page and "</textarea><script>" not in page and '"><i>' not in page


def test_htmx_gets_the_page_at_once(client):
    r = client.post("/designer/mira/traits", data={"group": "face", "tag": "smile"}, headers=HX, follow_redirects=False)
    assert r.status_code == 200 and 'id="workspace"' in r.text and "smile" in r.text


def test_settings(client, designer):
    post(client, "settings", rating="sensitive", subject="1boy", scene=" sitting,  park ", description="Calm.")
    d = mira(designer)
    assert (d.rating, d.subject, d.scene, d.description) == ("sensitive", "1boy", "sitting, park", "Calm.")
    post(client, "settings", 400, rating="teen", subject="1boy")
    post(client, "settings", 400, rating="safe", subject="2girls")


def test_loras(client, designer, pipeline):
    hits = client.get("/designer/mira/hits", params={"q": "hoo"}).text  # the beginning of a word is enough
    assert "Red hood" in hits and "Hats" not in hits and entry_id(HOOD) in hits
    post(client, "loras", id=entry_id(HOOD))
    assert "in use" in client.get("/designer/mira/hits", params={"q": "hood"}).text
    post(client, "loras/edit", file=HOOD, strength="0.55", trigger=" a,  b ")  # unticked
    x = mira(designer).loras[0]
    assert (x.strength, x.trigger, x.on) == (0.55, "a, b", False)
    assert "strength" in post(client, "loras/edit", 409, file=HOOD, strength="70", on="on").text
    post(client, "loras/edit", 409, file=HOOD, strength="lots", on="on")
    post(client, "loras", 409, id=entry_id(HOOD))
    post(client, "loras/remove", file=HOOD)
    assert mira(designer).loras == []
    pipeline.catalog.correct(entry_id(HOOD), Correction(hidden=True))
    assert "Red hood" not in client.get("/designer/mira/hits", params={"q": "hood"}).text
    post(client, "loras", 409, id=entry_id(HOOD))
    assert "No LoRA fits" in client.get("/designer/mira/hits", params={"q": "spaceship"}).text


def test_versions(client, designer):
    post(client, "traits/remove", tag="red hair")
    post(client, "restore", n=1)
    assert ("red hair", "user") in tags(designer) and mira(designer).version == 3
    post(client, "restore", 409, n=99)


# ---------- images ----------
def test_render(client, designer, worker):
    post(client, "render", use_illustrious="on", checkpoint_illustrious=WAI, checkpoint_anima=ANIMA, count="2", seed="5")
    images = mira(designer).images
    assert [(i.family, i.seed) for i in images] == [("illustrious", 5), ("illustrious", 6)]
    assert [(j.project, j.args[1]) for j in worker.jobs()] == [("design:mira", i.id) for i in images]
    page = client.get("/designer/mira").text
    assert 'hx-trigger="every 3s"' in page.split('id="design-images"')[1][:200]
    assert 'href="/designer/mira"' in client.get("/queue").text
    assert "at least one" in post(client, "render", 409, count="1").text
    post(client, "render", 400, use_anima="on", checkpoint_anima=ANIMA, count="many")
    post(client, "render", 400, use_anima="on", checkpoint_anima=ANIMA, count="1", seed="-3")


def test_a_blocked_render_queues_nothing(client, designer, worker):
    post(client, "traits", group="body", tag="loli")
    post(client, "settings", rating="nsfw", subject="1girl", scene="standing")
    page = client.get("/designer/mira").text
    assert "Nothing is rendered until" in page and "trait (body): loli" in page
    assert "adults only" in post(client, "render", 409, use_anima="on", checkpoint_anima=ANIMA, count="1").text
    assert worker.jobs() == [] and mira(designer).images == []


def test_images(client, designer, worker, fake_comfy):
    (a, b) = draw(designer, count=2)
    r = client.get(f"/design-files/mira/{a.path}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    post(client, f"images/{a.id}/pin")
    assert mira(designer).look == a.id and "cand picked" in client.get("/designer/mira").text
    post(client, f"images/{a.id}/unpin")
    assert mira(designer).look is None
    post(client, f"images/{b.id}/delete")
    assert client.get(f"/design-files/mira/{b.path}").status_code == 404
    post(client, f"images/{b.id}/pin", 409)
    post(client, f"images/{a.id}/frame", 404)
    fake_comfy.fail = True
    (c,) = draw(designer)
    post(client, f"images/{c.id}/retry"), post(client, f"images/{c.id}/retry")
    assert len(worker.jobs()) == 1


def test_files_of_others_are_not_served(client, designer):
    draw(designer)
    for url in ("/design-files/mira/..%2Fmira.json", "/design-files/..%2F_designs/mira.json", "/design-files/mira/mira.json",
                "/design-files/nope/i1.png"):
        assert client.get(url).status_code == 404


def test_an_image_that_reads_as_a_minor_cannot_be_pinned(client, designer, fake_comfy):
    fake_comfy.tags = "1girl, child"
    (i,) = draw(designer)
    post(client, "settings", rating="nsfw", subject="1girl", scene="standing")
    page = client.get("/designer/mira").text
    assert "reads it as a minor" in page and f"images/{i.id}/pin" not in page
    post(client, f"images/{i.id}/pin", 409)


# ---------- the rest ----------
def test_delete(client, designer, worker):
    draw(designer)
    post(client, "render", use_anima="on", checkpoint_anima=ANIMA, count="1")
    post(client, "delete", 400, confirm="other")
    post(client, "delete", confirm="mira")
    assert designer.store.names() == [] and worker.jobs() == [] and not designer.store.image_dir("mira").exists()
    assert client.get("/designer/mira").status_code == 404
    post(client, "traits", 404, group="face", tag="smile")


def test_while_comfyui_is_down(client, designer, fake_comfy, monkeypatch):
    from chargen.comfy import ComfyOffline

    def down(*a, **kw):
        raise ComfyOffline("ComfyUI unreachable")
    for f in ("node_info", "folder_paths", "lora_metadata"):
        monkeypatch.setattr(fake_comfy, f, down)
    assert client.get("/designer/mira").status_code == 200
    post(client, "render", use_anima="on", checkpoint_anima=ANIMA, count="1")  # waits for it
    assert mira(designer).images[0].checkpoint == ANIMA


def test_a_damaged_catalog_is_said(client, designer, pipeline):
    (pipeline.store.root / "_loras").mkdir()
    (pipeline.store.root / "_loras" / "catalog.json").write_text("{", encoding="utf-8")
    designer.store.update("mira", lambda d: d.loras.append(DesignLora(file=HOOD, family="illustrious")))
    r = client.get("/designer/mira")
    assert r.status_code == 200 and "is damaged" in r.text and "damaged" in client.get("/designer/mira/hits?q=hood").text


def test_no_id_of_another_page():
    """app.js finds elements by id on every page."""
    from pathlib import Path
    import chargen.web
    web = Path(chargen.web.__file__).parent
    mine = set(re.findall(r' id="([\w-]+)"', (web / "templates" / "design.html").read_text(encoding="utf-8")))
    used = set(re.findall(r'(?:getElementById\("|"#)([\w-]+)', (web / "static" / "app.js").read_text(encoding="utf-8")))
    others = "".join(f.read_text(encoding="utf-8") for f in (web / "templates").glob("*.html")
                     if f.name not in ("design.html", "designer.html"))
    assert mine & used and not {x for x in mine & used - {"show-nsfw"} if f'id="{x}"' in others}


def test_the_search_answer_replaces_the_old_hits(client):
    assert "hx-preserve" not in client.get("/designer/mira/hits", params={"q": "hood"}).text

def test_every_htmx_target_is_on_the_page(client, designer):
    draw(designer)
    page = client.get("/designer/mira").text
    ids = set(re.findall(r'id="([\w-]+)"', page))
    assert {x for x in re.findall(r'hx-(?:target|select)="#([\w-]+)"', page)} <= ids


def test_every_swapped_part_is_on_the_page(client):
    page = client.get("/designer/mira").text
    parts = {x.strip("#") for v in re.findall(r'hx-select-oob="([^"]+)"', page) for x in v.split(",")}
    assert parts >= {"render-go", "design-images"} and all(f'id="{x}"' in page for x in parts)


def test_ids_are_safe_whatever_the_file_is_called(client, designer):
    """htmx finds elements by id again after a swap, and escapes only the first apostrophe in one."""
    odd = "it's bob's, \"x\" #1.safetensors"
    designer.store.update("mira", lambda d: d.loras.append(DesignLora(file=odd, family="illustrious")))
    ids = re.findall(r' id="([^"]*)"', client.get("/designer/mira").text)
    assert f"strength-{entry_id(odd)}" in ids and all(re.fullmatch(r"[\w-]+", i) for i in ids) and len(ids) == len(set(ids))


def test_adult_images_stay_blurred(client, designer):
    designer.store.update("mira", lambda d: setattr(d, "rating", "explicit"))
    draw(designer)
    post(client, "settings", rating="safe", subject="1girl", scene="standing")
    (i,) = draw(designer)
    page = client.get("/designer/mira").text
    assert page.count('<figure class="cand nsfw">') == 1 and page.count('<figure class="cand">') == 1
    assert "project-card nsfw" not in client.get("/designer").text
    designer.pin("mira", mira(designer).images[0].id)
    assert "project-card nsfw" in client.get("/designer").text


def test_an_unread_image_can_be_read_again(client, designer, worker, pipeline, monkeypatch):
    (a,) = draw(designer)
    post(client, f"images/{a.id}/read", 409)
    monkeypatch.setattr(pipeline, "_read_tags", lambda uploaded: 1 / 0)
    (b,) = draw(designer)
    assert client.get("/designer/mira").text.count("/read\"") == 2  # action and hx-post of the one
    post(client, f"images/{b.id}/read"), post(client, f"images/{b.id}/read")
    assert [(j.fn, j.args) for j in worker.jobs()] == [(designer.read, ("design:mira", b.id))]
    assert 'hx-trigger="every 3s"' in client.get("/designer/mira").text  # until it is read


def test_the_search_says_that_nothing_is_known(client, fake_comfy, pipeline, monkeypatch):
    from chargen.comfy import ComfyOffline

    def down(*a):
        raise ComfyOffline("ComfyUI unreachable")
    monkeypatch.setattr(fake_comfy, "node_info", down), monkeypatch.setattr(fake_comfy, "folder_paths", down)
    page = client.get("/designer/mira/hits", params={"q": "hood"}).text
    assert "ComfyUI unreachable" in page and "No LoRA fits" not in page


def test_a_damaged_catalog_does_not_refuse_what_was_changed(client, designer, pipeline):
    designer.store.update("mira", lambda d: d.loras.append(DesignLora(file=HOOD, family="illustrious")))
    (pipeline.store.root / "_loras").mkdir()
    (pipeline.store.root / "_loras" / "catalog.json").write_text("{", encoding="utf-8")
    r = client.post("/designer/mira/traits", data={"group": "face", "tag": "smile"}, headers=HX)
    assert r.status_code == 200 and "is damaged" in r.text and 'id="refusal"' not in r.text
    assert ("smile", "user") in tags(designer)
    post(client, "render", 409, use_illustrious="on", checkpoint_illustrious=WAI, count="1")


def test_deleting_waits_for_the_running_image(client, designer, worker, monkeypatch):
    from types import SimpleNamespace
    from chargen.web import routes_scenes
    monkeypatch.setattr(routes_scenes, "STOP_WAIT", 0.2)
    monkeypatch.setattr(worker, "running_job", lambda: SimpleNamespace(project="design:Mira"))
    post(client, "delete", 409, confirm="mira")
    assert designer.store.names() == ["mira"]


# ---------- the chat ----------
from tests.test_design_chat import ai, said  # noqa: E402,F401  (a fixture)


def chat(client, worker, text="hello", **kw):
    """Send a message and let the worker's job answer it."""
    post(client, "chat", text=text, **kw)
    job = worker.jobs()[0]
    assert job.offline and job.project == "design:mira"
    worker._jobs.clear()
    job.fn(*job.args)
    return job.args[1]


def test_a_message_and_its_answer(client, designer, worker, ai):  # noqa: F811
    post(client, "render", use_illustrious="on", checkpoint_illustrious=WAI, count="2")
    post(client, "chat", text="a <b>hood</b>")
    assert [j.fn.__name__ for j in worker.jobs()] == ["answer", "render", "render"]  # before the images that wait
    page = client.get("/designer/mira").text
    log = page.split('id="chat-log"')[1]
    assert 'hx-trigger="every 2s"' in log[:400] and "waiting" in log and "a &lt;b&gt;hood&lt;/b&gt;" in log and "/cancel" in log
    assert "no answer yet" in post(client, "chat", 409, text="more").text
    ai.chat = said(dict(op="add_trait", group="face", tag="smile", why='"why" <i>'), dict(op="add_trait", group="face", tag="mole"),
                   dict(op="replace_trait", old_tag="red hair", tag="blue hair"), dict(op="remove_trait", tag="hat"),
                   dict(op="suggest_render"), reply="<script>hi</script>")
    job = worker.jobs()[0]
    job.fn(*job.args)
    log = client.get("/designer/mira").text.split('id="chat-log"')[1].split('id="chat-form"')[0]
    for part in ("&lt;script&gt;hi", "added smile", "undo all", "red hair → blue hair", "/agree", "not possible: hat is not in the design",
                 "render now", 'title="&#34;why&#34; &lt;i&gt;"'):
        assert part in log, part
    assert "<script>" not in log and "every 2s" not in log[:400]


def test_the_chats_buttons(client, designer, worker, ai):  # noqa: F811
    ai.chat = said(dict(op="add_trait", group="face", tag="smile"), dict(op="replace_trait", old_tag="red hair", tag="blue hair"))
    mid = chat(client, worker)
    m = mira(designer).message(mid)
    post(client, f"chat/{mid}/undo", change=m.changes[0].id)
    assert ("smile", "chat") not in tags(designer) and ">redo<" in client.get("/designer/mira").text
    post(client, f"chat/{mid}/agree", change=m.changes[0].id), post(client, f"chat/{mid}/agree", change=m.suggestions[0].id)
    assert tags(designer) == [("blue hair", "user"), ("green eyes", "user"), ("smile", "chat")]
    post(client, f"chat/{mid}/undo")
    assert tags(designer) == [("red hair", "user"), ("green eyes", "user")]
    assert "nothing to undo" in post(client, f"chat/{mid}/undo", 409).text
    post(client, f"chat/{mid}/dance", 404), post(client, "chat/nope/undo", 409), post(client, "chat", 409, text=" ")


def test_cancel_and_ask_again(client, designer, worker, ai, pipeline):  # noqa: F811
    worker._cleanup = pipeline.cancelled
    post(client, "chat", text="hello")
    mid = mira(designer).messages[0].id
    post(client, f"chat/{mid}/cancel")
    assert worker.jobs() == [] and mira(designer).message(mid).error == "cancelled"
    assert "ask again" in client.get("/designer/mira").text
    post(client, f"chat/{mid}/retry"), post(client, f"chat/{mid}/retry")
    assert len(worker.jobs()) == 1


def test_an_image_goes_with_a_message(client, designer, worker, ai):  # noqa: F811
    (i,) = draw(designer)
    assert f'data-show-ai="{i.id}"' in client.get("/designer/mira").text
    chat(client, worker, image=i.id)
    assert ai.llm.asked[-1].image.name == i.path and "the image shown to the AI" in client.get("/designer/mira").text
    designer.delete_image("mira", i.id)
    assert "the image shown to the AI" not in client.get("/designer/mira").text


def test_a_lora_changed_by_hand_is_the_users(client, designer, worker, ai):  # noqa: F811
    ai.chat = said(dict(op="add_lora", lora="L1"))
    chat(client, worker)
    file = mira(designer).loras[0].file
    assert mira(designer).loras[0].by == "chat" and "ask the AI if they go together" not in client.get("/designer/mira").text
    post(client, "loras/edit", file=file, strength="0.5", on="on")
    assert mira(designer).loras[0].by == "user"
    designer.change("mira", "x", lambda d: [designer.lora_of(entry_id(HAT))])
    assert "ask the AI if they go together" in client.get("/designer/mira").text


def test_without_the_ai(client, pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.llm, "problems", lambda: ["Basalt is not installed"])
    page = client.get("/designer/mira")
    assert page.status_code == 200 and "Basalt is not installed" in page.text


def test_cancel_a_message_that_is_being_answered_or_lost_its_job(client, designer, worker, ai):  # noqa: F811
    post(client, "chat", text="hello")
    mid, job = mira(designer).messages[0].id, worker.jobs()[0]
    worker._jobs.clear()
    worker.current_job = job
    designer.store.update("mira", lambda d: setattr(d.messages[0], "status", "running"))
    page = client.get("/designer/mira").text
    assert "thinking" in page and "every 2s" in page.split('id="chat-log"')[1][:400]
    post(client, f"chat/{mid}/cancel")
    assert job.cancelled and mira(designer).message(mid).open  # the job itself says when it has stopped
    worker.current_job = None
    post(client, f"chat/{mid}/cancel")
    assert mira(designer).message(mid).error == "cancelled"


def test_the_button_about_the_loras_only_gets_suggestions(client, designer, worker, ai):  # noqa: F811
    for f in (HOOD, HAT):
        designer.change("mira", "x", lambda d, f=f: [designer.lora_of(entry_id(f))])
    assert 'name="only_suggest"' in client.get("/designer/mira").text
    ai.chat = said(dict(op="add_trait", group="face", tag="smile"))
    chat(client, worker, only_suggest="1")
    assert mira(designer).messages[0].changes == [] and len(mira(designer).messages[0].suggestions) == 1


def test_one_setting_at_a_time(client, designer):
    before = mira(designer)
    post(client, "settings", rating="sensitive")
    d = mira(designer)
    assert d.rating == "sensitive" and (d.subject, d.scene, d.description) == (before.subject, before.scene, before.description)
    post(client, "settings", scene="")
    assert mira(designer).scene == "" and mira(designer).rating == "sensitive"


# ---------- edits, differences and the project ----------
def test_edit_the_pinned_image(client, designer, worker):
    page = client.get("/designer/mira").text
    assert "Pin the image you like best" in page and '<span id="edit-go"><button class="primary" disabled>' in page
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    page = client.get("/designer/mira").text
    assert '<span id="edit-go"><button class="primary">' in page and f'name="of" value="{i.id}"' in page
    assert "another image is pinned" in post(client, "edit", 409, instruction="a hat", of="other").text
    post(client, "edit", instruction="a <b>hat</b>", count="2")
    job, _ = worker.jobs()
    job.fn(*job.args)
    page = client.get("/designer/mira").text
    assert "edited: a &lt;b&gt;hat&lt;/b&gt;" in page and "Qwen-Image" in page
    post(client, "edit", 409, instruction=" "), post(client, "edit", 400, instruction="x", count="two")


def test_the_chats_edit_is_one_click(client, designer, worker, ai):  # noqa: F811
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    ai.chat = said(dict(op="suggest_edit", text='a "hat"'))
    chat(client, worker)
    page = client.get("/designer/mira").text
    assert "pinned image: a &#34;hat&#34;</span>" in page and '"sm">change it<' in page
    (other,) = draw(designer)
    designer.pin("mira", other.id)
    assert 'disabled title="it was suggested for another image">change it<' in client.get("/designer/mira").text


def test_take_over_what_an_image_shows(client, designer):
    (i,) = draw(designer)
    page = client.get("/designer/mira").text
    assert 'name="remove" value="red hair"' in page and 'name="add" value="short hair"' in page
    post(client, f"images/{i.id}/traits", add="short hair"), post(client, f"images/{i.id}/traits", remove="red hair")
    assert tags(designer) == [("green eyes", "user"), ("short hair", "user")]
    assert "not there any more" in post(client, f"images/{i.id}/traits", 409, add="short hair").text


def test_make_a_project(client, designer, store):
    assert "Pin the image the project starts from" in client.get("/designer/mira").text
    post(client, "project", 409, project="Mira2")
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    r = post(client, "project", project="Mira2")
    assert r.headers["location"] == "/p/Mira2/bible"
    page = client.get("/p/Mira2/bible").text
    assert 'href="/designer/mira"' in page and "what came from the design" in page and "mira2chr" in page
    assert 'href="/p/Mira2"' in client.get("/designer/mira").text
    assert "exists already" in post(client, "project", 409, project="Mira2").text
    store.delete("Mira2")
    assert "The project Mira2 was deleted" in client.get("/designer/mira").text
    post(client, "project", project="Mira3")
    client.post("/designer/mira/delete", data={"confirm": "mira"})
    assert "mira (deleted)" in client.get("/p/Mira3/bible").text


def test_make_a_project_by_htmx(client, designer, store):
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    hx = {"HX-Request": "true"}
    r = client.post("/designer/mira/project", data={"project": "../x"}, headers=hx)
    assert r.status_code == 409 and 'data-url="/designer/mira"' in r.text and "HX-Redirect" not in r.headers
    r = client.post("/designer/mira/project", data={"project": "Mira2"}, headers=hx)
    assert r.status_code == 200 and r.headers["HX-Redirect"] == "/p/Mira2/bible" and store.load("Mira2").design == "mira"


def test_the_cards_follow_the_rating_and_the_blocks(client, designer):
    go = lambda page, what: re.search(f'id="{what}-go"><button[^>]*>', page).group(0)
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    page = client.get("/designer/mira").text
    assert "Rating: safe." in page.replace("</span>", "") and all("disabled" not in go(page, x) for x in ("edit", "project", "render"))
    designer.store.update("mira", lambda d: setattr(d.image(i.id), "adult", True))
    assert "Rating: nsfw (the pinned image is rated higher than the design)" in client.get("/designer/mira").text
    designer.store.update("mira", lambda d: (setattr(d, "rating", "explicit"), setattr(d.image(i.id), "tags", ["child", "hat"])))
    page = client.get("/designer/mira").text
    assert "Rating: explicit" in page and all("disabled" in go(page, x) for x in ("edit", "project", "render"))
    assert 'name="add"' not in page and 'name="remove"' not in page  # nothing is taken over from a blocked image
    for part in ("edit-go", "project-go", "project-rating"):  # swapped when a field saves itself
        assert f"#{part}" in page and f'id="{part}"' in page
