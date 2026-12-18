import json
import re

import pytest

from chargen import pipeline as pl
from tests.conftest import png_bytes
from tests.test_web import client  # noqa: F401  (fixture)

FORM = {"negative": "bad", "model": "anima-base-v1.0.safetensors", "strength": "1", "seed": "0"}


def _lora_project(store, tmp_path, fake_comfy):
    store.create("hero", "h.png", png_bytes((64, 64)))
    store.update("hero", lambda p: setattr(p.bible, "trigger", "herochr"))
    lora = store.dir("hero") / "lora"
    lora.mkdir()
    (lora / "run.json").write_text(json.dumps({"run_id": "r1", "name": "herochr"}))
    for f in ("herochr-000002_comfy.safetensors", "herochr_comfy.safetensors"):
        (lora / f).write_bytes(b"x")
    fake_comfy.folders = {"loras": [str(tmp_path / "loras")]}


def test_test_page_suggests_prompts_and_lists_epochs(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)
    page = client.get("/p/hero/test").text
    assert "epoch 2" in page and "final" in page
    assert page.count('name="prompt"') == 7  # six suggestions plus an empty one to add
    assert "herochr" in page and store.load("hero").grid.prompts == []  # shown, not saved by a GET


def test_render_grid_saves_settings_and_renders(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)
    client.get("/p/hero/test")
    client.post("/p/hero/test", data=FORM | {"prompt": ["1girl, herochr", "  ", "1boy"], "strength": "0.8",
                                             "seed": "5", "action": "render"})
    g = store.load("hero").grid
    assert g.prompts == ["1girl, herochr", "1boy"] and g.strength == 0.8 and g.seed == 5  # blank rows dropped
    assert len(g.cells) == 4 and all(c.status == "done" for c in g.cells)  # InlineWorker renders right away
    page = client.get("/p/hero/test").text
    assert len(set(re.findall(r"/files/hero/test/t\w+\.png", page))) == 4


def test_changed_settings_dim_the_old_cells(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)
    client.post("/p/hero/test", data=FORM | {"prompt": ["1girl"], "action": "render"})
    client.post("/p/hero/test", data=FORM | {"prompt": ["1girl"], "strength": "0.5", "action": "save"})
    assert client.get("/p/hero/test").text.count("cand stale") == 2


def test_reset_restores_suggestions(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)
    client.post("/p/hero/test", data=FORM | {"prompt": ["x"], "action": "save"})
    assert store.load("hero").grid.prompts == ["x"]
    # half-typed fields do not block a reset: it uses none of them
    client.post("/p/hero/test", data=FORM | {"prompt": ["x"], "strength": "", "action": "reset"})
    assert len(store.load("hero").grid.prompts) == 6


def test_render_without_lora_shows_the_reason(client, store):
    store.create("hero", "h.png", png_bytes((64, 64)))
    page = client.get("/p/hero/test").text
    assert "No LoRA yet" in page
    r = client.post("/p/hero/test", data=FORM | {"prompt": ["x"], "action": "render"})
    assert r.status_code == 200 and "no trained LoRA" in r.text


def test_bad_grid_settings_are_rejected(client, store):
    store.create("hero", "h.png", png_bytes((64, 64)))
    client.post("/p/hero/test", data=FORM | {"prompt": ["kept"], "action": "save"})
    before = store.load("hero").grid
    for bad in ({"strength": "9"}, {"seed": "abc"}, {"prompt": ["", " "]}):
        assert client.post("/p/hero/test", data=FORM | {"prompt": ["x"], "action": "render"} | bad).status_code == 400
    assert store.load("hero").grid == before  # nothing half-applied, no image deleted


def test_train_and_cancel_routes(client, store, pipeline, monkeypatch, tmp_path):
    store.create("hero", "h.png", png_bytes((64, 64)))
    r = client.post("/p/hero/train", data={"epochs": "4", "dim": "16", "lr": "0.0001"})
    assert r.status_code == 409 and "export" in r.text  # refused at once, not failed in the queue
    (store.dir("hero") / "dataset" / "dataset.toml").write_text("")
    pipeline.training_dir = tmp_path / "training"
    (pipeline.training_dir / "sd-scripts").mkdir(parents=True)
    monkeypatch.setattr(pl, "run_training", lambda *a, **k: None)
    client.post("/p/hero/train", data={"epochs": "4", "dim": "16", "lr": "0.0001"})
    t = store.load("hero").training
    assert (t.status, t.epochs, t.dim, t.lr) == ("done", 4, 16, 1e-4)
    store.update("hero", lambda p: setattr(p.training, "status", "queued"))
    assert client.post("/p/hero/train", data={"epochs": "4", "dim": "16", "lr": "1e-4"}).status_code == 409
    client.post("/p/hero/train/cancel")
    assert store.load("hero").training.status == "cancelled"


def test_cancel_a_running_training_kills_it(client, store, monkeypatch):
    from chargen import training
    store.create("hero", "h.png", png_bytes((64, 64)))
    store.update("hero", lambda p: setattr(p.training, "status", "running"))
    called = []
    monkeypatch.setattr(training, "cancel", lambda name: called.append(name) or True)
    client.post("/p/hero/train/cancel")
    assert called == ["hero"] and store.load("hero").training.status == "running"  # the job records the outcome


def test_train_rejects_bad_settings(client, store):
    store.create("hero", "h.png", png_bytes((64, 64)))
    assert client.post("/p/hero/train", data={"epochs": "0", "dim": "16", "lr": "1e-4"}).status_code == 400
    assert client.post("/p/hero/train", data={"epochs": "2", "dim": "16", "lr": "fast"}).status_code == 400


def test_failed_cell_retry(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)
    fake_comfy.fail = True
    client.post("/p/hero/test", data=FORM | {"prompt": ["1girl"], "action": "render"})
    cid = store.load("hero").grid.cells[0].id
    assert "failed: boom" in client.get("/p/hero/test").text
    fake_comfy.fail = False
    client.post(f"/p/hero/test/{cid}/retry")
    assert store.load("hero").grid.cell(cid).status == "done"


def test_training_progress_and_log_are_shown(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)

    def apply(p):
        p.training.status, p.training.step, p.training.total, p.training.epoch, p.training.epochs = "running", 240, 440, 6, 10
    store.update("hero", apply)
    (store.dir("hero") / "lora" / "train.log").write_text("caching latents\nsteps: 55%\n", encoding="utf-8")
    page = client.get("/p/hero/test").text
    assert "240 / 440" in page and "epoch 6 / 10" in page and "caching latents" in page
    assert 'action="/p/hero/train/cancel"' in page and 'hx-trigger="every 3s' in page  # polls while training
    r = client.post("/p/hero/test", data=FORM | {"prompt": ["1girl"], "action": "render"})
    assert "training is queued or running" in r.text  # the grid waits for the new LoRA


def test_unknown_project_is_404(client):
    assert client.get("/p/nope/test").status_code == 404
    assert client.post("/p/nope/train", data={"epochs": "2", "dim": "16", "lr": "1e-4"}).status_code == 404


def test_stale_cells_follow_the_pipeline_rule(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)
    client.post("/p/hero/test", data=FORM | {"prompt": ["1girl, herochr"], "action": "render"})
    for change in ({"negative": "other"}, {"seed": "7"}, {"model": "JANIMA_v10.safetensors"}):
        client.post("/p/hero/test", data=FORM | {"prompt": ["1girl, herochr"], "action": "save"} | change)
        assert client.get("/p/hero/test").text.count("cand stale") == 2, change
    client.post("/p/hero/test", data=FORM | {"prompt": ["1girl, herochr"], "action": "save"})
    assert "cand stale" not in client.get("/p/hero/test").text


def test_a_visit_before_the_trigger_is_set_saves_nothing(client, store):
    store.create("hero", "h.png", png_bytes((64, 64)))  # analysis has not set a trigger yet
    client.get("/p/hero/test")
    assert store.load("hero").grid.prompts == []
    store.update("hero", lambda p: setattr(p.bible, "trigger", "herochr"))
    assert "herochr" in client.get("/p/hero/test").text  # suggestions follow the bible until saved


def test_warns_when_no_prompt_has_the_trigger(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)
    client.post("/p/hero/test", data=FORM | {"prompt": ["1girl, oldchr"], "action": "save"})
    assert "No prompt contains the trigger" in client.get("/p/hero/test").text
    client.post("/p/hero/test", data=FORM | {"prompt": ["1girl, herochr"], "action": "save"})
    assert "No prompt contains the trigger" not in client.get("/p/hero/test").text


def test_model_missing_from_comfyui_is_labelled(client, store, pipeline, fake_comfy):
    store.create("hero", "h.png", png_bytes((64, 64)))
    store.update("hero", lambda p: setattr(p.grid, "model", "anima-base-v1.0.safetensors"))
    page = client.get("/p/hero/test").text
    assert "anima-base-v1.0.safetensors</option>" in page  # ComfyUI lists nothing: no claim either way
    fake_comfy.unets = ["JANIMA_v10.safetensors"]
    pipeline._unets = None  # the list is cached for a minute
    page = client.get("/p/hero/test").text
    assert "anima-base-v1.0.safetensors (not in ComfyUI)" in page and ">JANIMA_v10.safetensors</option>" in page


def test_render_button_and_training_form_while_polling(client, store, pipeline, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)
    (store.dir("hero") / "dataset" / "dataset.toml").write_text("")
    pipeline.training_dir = tmp_path / "training"
    (pipeline.training_dir / "sd-scripts").mkdir(parents=True)
    store.update("hero", lambda p: setattr(p.training, "status", "queued"))
    page = client.get("/p/hero/test").text
    assert re.search(r'<button form="grid-form"[^>]*disabled', page) and 'id="train-form"' not in page
    store.update("hero", lambda p: setattr(p.training, "status", "done"))
    page = client.get("/p/hero/test").text
    assert not re.search(r'<button form="grid-form"[^>]*disabled', page)
    assert 'id="train-form" hx-preserve="true"' in page  # typed epochs survive the poll
    assert "Train again? This replaces the current LoRA" in page  # a LoRA exists: confirm first


def test_regularization_option_on_the_train_form(client, store, pipeline, monkeypatch, tmp_path):
    store.create("hero", "h.png", png_bytes((64, 64)))
    store.create_concept("suit", "outfit", [("a.png", png_bytes())])
    for name in ("hero", "suit"):
        (store.dir(name) / "dataset").mkdir(exist_ok=True)
        (store.dir(name) / "dataset" / "dataset.toml").write_text("")
    pipeline.training_dir = tmp_path / "training"
    (pipeline.training_dir / "sd-scripts").mkdir(parents=True)
    box = re.compile(r'<input[^>]*name="reg"[^>]*>')
    assert "checked" not in box.search(client.get("/p/hero/test").text).group(0)  # characters: off by default
    assert "checked" in box.search(client.get("/p/suit/test").text).group(0)  # concepts: on
    seen = []
    monkeypatch.setattr(pl, "run_training", lambda store, pipe, name, settings, **k: seen.append(settings.reg))
    client.post("/p/hero/train", data={"epochs": "4", "dim": "16", "lr": "0.0001", "reg": "on"})
    client.post("/p/suit/train", data={"epochs": "4", "dim": "16", "lr": "0.0001"})
    assert seen == [True, False] and store.load("hero").training.reg
    assert store.load("hero").options.reg_images and not store.load("suit").options.reg_images  # remembered


def test_regularization_progress_is_shown(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)

    def apply(p):
        p.training.status, p.training.reg, p.training.reg_done, p.training.reg_total = "running", True, 5, 27
    store.update("hero", apply)
    assert "regularization images 5 / 27" in client.get("/p/hero/test").text


@pytest.mark.parametrize("rating", ["safe", "sensitive", "nsfw", "explicit"])
def test_row_labels_drop_any_rating_prefix(rating):
    from chargen.rating import quality
    from chargen.web.routes_lora import short_prompt
    assert short_prompt(f"{quality(rating)}, 1girl, solo") == "1girl, solo"
    assert short_prompt("1girl, solo") == "1girl, solo"



def _trainable(store, pipeline, tmp_path, monkeypatch):
    store.create("hero", "h.png", png_bytes((64, 64)))
    (store.dir("hero") / "dataset" / "dataset.toml").write_text("")
    pipeline.training_dir = tmp_path / "training"
    (pipeline.training_dir / "sd-scripts").mkdir(parents=True)
    monkeypatch.setattr(pl, "run_training", lambda *a, **k: None)


def test_train_on_moss_takes_its_defaults_and_the_grid(client, store, pipeline, tmp_path, monkeypatch):
    _trainable(store, pipeline, tmp_path, monkeypatch)
    store.update("hero", lambda p: setattr(p.grid, "model", "anima-base-v1.0.safetensors"))
    client.post("/p/hero/train", data={"model": "hassakuMoss2.safetensors"})  # epochs, rank, LR left out
    p = store.load("hero")
    assert (p.training.model, p.training.epochs, p.training.dim, p.training.lr) == (
        "hassakuMoss2.safetensors", 4, 16, 1e-4)
    assert p.grid.model == "hassakuMoss2.safetensors"
    r = client.post("/p/hero/train", data={"model": "flux1-dev.safetensors"})
    assert r.status_code == 400 and "no training backend" in r.text


def test_train_form_lists_models_by_backend(client, store, pipeline, tmp_path, monkeypatch, fake_comfy):
    _trainable(store, pipeline, tmp_path, monkeypatch)
    fake_comfy.unets = ["anima-base-v1.0.safetensors", "hassakuMoss2.safetensors", "flux1-dev.safetensors"]
    page = client.get("/p/hero/test").text
    form = page[page.index('id="train-form"'):page.index("</form>", page.index('id="train-form"'))]
    assert '<optgroup label="Anima">' in form and '<optgroup label="MOSS-Image">' in form and "flux1-dev" not in form
    assert ('value="hassakuMoss2.safetensors" data-backend="moss" data-epochs="4" data-dim="16" data-lr="0.0001" '
            'selected') in form
    assert 'name="epochs" type="number" min="1" max="100" value="4"' in form  # a new project: MOSS's defaults


def test_grid_form_offers_only_the_trained_backends_models(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)  # an Anima run
    store.update("hero", lambda p: setattr(p.grid, "model", "anima-base-v1.0.safetensors"))
    fake_comfy.unets = ["anima-base-v1.0.safetensors", "hassakuMoss2.safetensors"]
    page = client.get("/p/hero/test").text
    grid = page[page.index('id="grid-form"'):]
    assert ">anima-base-v1.0.safetensors</option>" in grid and "hassakuMoss2" not in grid
    assert "_comfy.safetensors</span>" in page  # Anima LoRAs are converted for ComfyUI



def test_a_model_comfyui_has_is_not_marked_missing_after_a_cross_backend_queue(client, store, tmp_path, fake_comfy):
    _lora_project(store, tmp_path, fake_comfy)  # an Anima run; a MOSS training was just queued:
    store.update("hero", lambda p: setattr(p.grid, "model", "hassakuMoss2.safetensors"))
    fake_comfy.unets = ["anima-base-v1.0.safetensors", "hassakuMoss2.safetensors"]
    grid = client.get("/p/hero/test").text.split('id="grid-form"', 1)[1]
    assert ">hassakuMoss2.safetensors</option>" in grid and "(not in ComfyUI)" not in grid


def test_grid_form_model_change_takes_the_backends_default_negative(client, store):
    from chargen import backends
    store.create("hero", "h.png", png_bytes((64, 64)))  # new: MOSS with its default negative
    client.post("/p/hero/test", data=FORM | {"negative": backends.MOSS.negative, "prompt": ["x"], "action": "save"})
    g = store.load("hero").grid
    assert (g.model, g.negative) == ("anima-base-v1.0.safetensors", backends.ANIMA.negative)
    client.post("/p/hero/test", data=FORM | {"negative": "mine", "model": "hassakuMoss2.safetensors", "prompt": ["x"],
                                             "action": "save"})
    assert store.load("hero").grid.negative == "mine"  # a hand-written one is kept


def test_the_model_cannot_change_while_a_training_waits(client, store):
    store.create("hero", "h.png", png_bytes((64, 64)))
    store.update("hero", lambda p: setattr(p.training, "status", "queued"))
    r = client.post("/p/hero/test", data=FORM | {"prompt": ["x"], "action": "save"})  # FORM: Anima
    assert r.status_code == 409 and "training" in r.text
    assert store.load("hero").grid.model == "hassakuMoss2.safetensors"
    keep = FORM | {"model": "hassakuMoss2.safetensors", "prompt": ["y"], "action": "save"}
    assert client.post("/p/hero/test", data=keep).status_code in (200, 303)  # other fields still save
    assert store.load("hero").grid.prompts == ["y"]


@pytest.mark.parametrize("last_model, grid_model, expected", [
    ("hassakuMoss2.safetensors", "hassakuMoss2.safetensors", "6"),  # the last run's values
    ("", "anima-base-v1.0.safetensors", "6"),  # a run from before backends was Anima
    ("anima-base-v1.0.safetensors", "hassakuMoss2.safetensors", "4"),  # another backend: its defaults
])
def test_train_form_values_after_a_training(client, store, pipeline, tmp_path, monkeypatch, last_model, grid_model,
                                            expected):
    _trainable(store, pipeline, tmp_path, monkeypatch)
    store.update("hero", lambda p: (setattr(p.training, "status", "done"), setattr(p.training, "epochs", 6),
                                    setattr(p.training, "model", last_model), setattr(p.grid, "model", grid_model)))
    assert f'name="epochs" type="number" min="1" max="100" value="{expected}"' in client.get("/p/hero/test").text


# ---------- "use this epoch" ----------
def _moss_lora_project(store, tmp_path, fake_comfy):
    store.create("hero", "h.png", png_bytes((64, 64)))
    store.update("hero", lambda p: setattr(p.bible, "trigger", "herochr"))
    lora = store.dir("hero") / "lora"
    lora.mkdir()
    (lora / "run.json").write_text(json.dumps({"run_id": "r1", "name": "herochr", "backend": "moss",
                                               "model": "hassakuMoss2.safetensors"}))
    for f in ("herochr-000001.safetensors", "herochr.safetensors"):
        (lora / f).write_bytes(b"x")
    fake_comfy.folders = {"loras": [str(tmp_path / "loras")]}


def test_use_this_epoch(client, store, tmp_path, fake_comfy):
    _moss_lora_project(store, tmp_path, fake_comfy)
    page = client.get("/p/hero/test").text
    assert page.count("use this epoch") == 2  # one per column
    assert page.count('name="run_id" value="r1"') == 2  # a page of another training cannot choose
    r = client.post("/p/hero/lora/choose", data={"epoch": "final", "strength": "0.9", "run_id": "r1"},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/hero/test"
    c = store.load("hero").lora
    assert (c.epoch, c.strength, c.backend) == ("final", 0.9, "moss")
    page = client.get("/p/hero/test").text
    assert "in use" in page and page.count("use this epoch") == 1 and ">update</button>" in page
    client.post("/p/hero/lora/choose", data={"epoch": "final", "strength": "0.7", "run_id": "r1"})
    assert store.load("hero").lora.strength == 0.7  # the chosen column changes its strength in place
    assert client.post("/p/hero/lora/choose", data={"epoch": "final", "strength": "1",
                                                    "run_id": "r0"}).status_code == 409


def test_use_this_epoch_rejects_bad_input(client, store, tmp_path, fake_comfy):
    _moss_lora_project(store, tmp_path, fake_comfy)
    for bad in ("5", "abc", "", "nan", "-1"):
        assert client.post("/p/hero/lora/choose", data={"epoch": "final", "strength": bad}).status_code == 400
    assert client.post("/p/hero/lora/choose", data={"epoch": "000009", "strength": "1"}).status_code == 409
    assert client.post("/p/nope/lora/choose", data={"epoch": "final", "strength": "1"}).status_code == 404
    assert store.load("hero").lora is None


def test_a_choice_from_an_older_training_warns(client, store, tmp_path, fake_comfy):
    _moss_lora_project(store, tmp_path, fake_comfy)
    client.post("/p/hero/lora/choose", data={"epoch": "final", "strength": "1"})
    (store.dir("hero") / "lora" / "run.json").write_text(json.dumps({"run_id": "r2", "name": "herochr",
                                                                     "backend": "moss"}))
    page = client.get("/p/hero/test").text
    assert "chosen from an older training" in page and "in use" not in page and "(final)" in page


def test_projects_page_shows_lora_ready(client, store, tmp_path, fake_comfy):
    _moss_lora_project(store, tmp_path, fake_comfy)
    assert "LoRA ready" not in client.get("/").text
    client.post("/p/hero/lora/choose", data={"epoch": "000001", "strength": "1"})
    assert "LoRA ready" in client.get("/").text
    (store.dir("hero") / "lora" / "herochr-000001.safetensors").unlink()
    assert "LoRA ready" not in client.get("/").text


def test_lora_ready_is_only_for_scene_backends(client, store, tmp_path, fake_comfy):
    _moss_lora_project(store, tmp_path, fake_comfy)
    client.post("/p/hero/lora/choose", data={"epoch": "000001", "strength": "1"})

    def anima(p):
        p.lora.backend = "anima"
    store.update("hero", anima)
    assert "LoRA ready" not in client.get("/").text  # scenes refuse Anima LoRAs



def test_while_training_the_choice_shows_but_cannot_change(client, store, tmp_path, fake_comfy):
    _moss_lora_project(store, tmp_path, fake_comfy)
    client.post("/p/hero/lora/choose", data={"epoch": "final", "strength": "1"})
    store.update("hero", lambda p: setattr(p.training, "status", "running"))
    page = client.get("/p/hero/test").text
    assert "in use" in page and 'action="/p/hero/lora/choose"' not in page
