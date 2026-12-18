import json

import pytest

from chargen import pipeline as pl
from chargen.models import GridCell
from chargen.pipeline import PipelineError
from chargen.training import TrainingCancelled, TrainingError
from chargen.workflow import find_node


def _trained(store, project, tmp_path, fake_comfy, epochs=("000002", "final")):
    store.update(project, lambda p: setattr(p.bible, "trigger", "demochr"))
    lora = store.dir(project) / "lora"
    lora.mkdir()
    (lora / "run.json").write_text(json.dumps({"run_id": "r1", "name": "demochr"}))
    for e in epochs:
        stem = "demochr" if e == "final" else f"demochr-{e}"
        (lora / f"{stem}_comfy.safetensors").write_bytes(b"lora")
    fake_comfy.folders = {"loras": [str(tmp_path / "loras")]}
    store.update(project, lambda p: (setattr(p.grid, "prompts", ["1girl, demochr", "1girl"]),
                                     setattr(p.grid, "model", "anima-base-v1.0.safetensors")))  # an Anima run


# ---------- grid ----------
def test_queue_grid_queues_every_prompt_epoch_slot_once(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    assert len(pipeline.queue_test_grid(project)) == 4
    assert pipeline.queue_test_grid(project) == []  # current cells are kept
    store.update(project, lambda p: p.grid.prompts.__setitem__(1, "1boy"))
    assert len(pipeline.queue_test_grid(project)) == 2  # only the edited row
    cells = store.load(project).grid.cells
    assert len(cells) == 4 and {c.text for c in cells} == {"1girl, demochr", "1boy"}  # stale cells replaced


def test_changed_settings_requeue_everything(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    pipeline.queue_test_grid(project)
    store.update(project, lambda p: setattr(p.grid, "strength", 0.7))
    assert len(pipeline.queue_test_grid(project)) == 4
    store.update(project, lambda p: p.grid.prompts.pop())
    assert pipeline.queue_test_grid(project) == []
    assert len(store.load(project).grid.cells) == 2  # the deleted row's cells are dropped


def test_stale_cell_images_are_deleted(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    for cid in pipeline.queue_test_grid(project):
        pipeline.render_test_cell(project, cid)
    paths = [store.path(project, c.path) for c in store.load(project).grid.cells]
    assert all(p.is_file() for p in paths)
    store.update(project, lambda p: setattr(p.grid, "seed", 9))
    pipeline.queue_test_grid(project)
    assert not any(p.exists() for p in paths)


def test_cells_share_seeds_across_epochs(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    pipeline.queue_test_grid(project)
    by_row: dict[int, set[int]] = {}
    for c in store.load(project).grid.cells:
        by_row.setdefault(c.prompt, set()).add(c.seed)
    assert all(len(s) == 1 for s in by_row.values()) and by_row[0] != by_row[1]


def test_render_cell_links_the_lora_and_saves_the_image(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    cid = pipeline.queue_test_grid(project)[0]
    pipeline.render_test_cell(project, cid)
    c = store.load(project).grid.cell(cid)
    assert c.status == "done" and store.path(project, c.path).is_file() and c.job_id
    wf = fake_comfy.runs[-1]
    lora = wf[find_node(wf, "IN_LORA")]["inputs"]["lora_name"]
    assert lora.startswith("chargen") and "r1" in lora and (tmp_path / "loras" / lora).is_file()
    assert wf[find_node(wf, "IN_PROMPT")]["inputs"]["text"] == c.text


def test_render_cell_converts_a_missing_epoch_first(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy, epochs=("final",))
    raw = store.dir(project) / "lora" / "demochr-000004.safetensors"
    raw.write_bytes(b"raw")
    converted = []

    def convert(path):
        converted.append(path)
        path.with_name(path.stem + "_comfy.safetensors").write_bytes(b"c")
    pipeline.convert = convert
    for cid in pipeline.queue_test_grid(project):
        pipeline.render_test_cell(project, cid)
    assert converted == [raw]  # once, although two rows use that epoch
    assert all(c.status == "done" for c in store.load(project).grid.cells)


def test_render_cell_errors_stay_on_the_cell(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    cid = pipeline.queue_test_grid(project)[0]
    fake_comfy.fail = True
    pipeline.render_test_cell(project, cid)
    c = store.load(project).grid.cell(cid)
    assert c.status == "failed" and "boom" in c.error
    fake_comfy.fail = False
    assert pipeline.retry_test_cell(project, cid) == cid
    assert pipeline.retry_test_cell(project, cid) is None  # already queued again
    pipeline.render_test_cell(project, cid)
    assert store.load(project).grid.cell(cid).status == "done"


def test_render_cell_of_a_replaced_training_fails(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    cid = pipeline.queue_test_grid(project)[0]
    (store.dir(project) / "lora" / "run.json").write_text(json.dumps({"run_id": "r2", "name": "demochr"}))
    pipeline.render_test_cell(project, cid)
    assert "newer training" in store.load(project).grid.cell(cid).error


def test_failed_cells_are_requeued_by_render_grid(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    cid = pipeline.queue_test_grid(project)[0]
    fake_comfy.fail = True
    pipeline.render_test_cell(project, cid)
    assert len(pipeline.queue_test_grid(project)) == 1


def test_grid_refused_while_training_and_without_lora(store, pipeline, project, tmp_path, fake_comfy):
    store.update(project, lambda p: setattr(p.grid, "prompts", ["x"]))
    with pytest.raises(PipelineError, match="no trained LoRA"):
        pipeline.queue_test_grid(project)
    _trained(store, project, tmp_path, fake_comfy)
    store.update(project, lambda p: setattr(p.training, "status", "running"))
    with pytest.raises(PipelineError, match="training"):
        pipeline.queue_test_grid(project)


def test_render_models_by_backend(pipeline, fake_comfy):
    fake_comfy.unets = ["anima-base-v1.0.safetensors", "JANIMA_v10.safetensors", "flux.safetensors",
                        "Anima\\custom_v2.safetensors", "hassakuMoss2.safetensors"]
    assert pipeline.render_models() == {
        "anima": ["anima-base-v1.0.safetensors", "JANIMA_v10.safetensors", "Anima\\custom_v2.safetensors"],
        "moss": ["hassakuMoss2.safetensors"]}


# ---------- training ----------
@pytest.fixture
def trainable(store, pipeline, project, tmp_path):
    """An exported dataset and a (fake) training environment."""
    (store.dir(project) / "dataset" / "dataset.toml").write_text("")
    pipeline.training_dir = tmp_path / "training"
    (pipeline.training_dir / "sd-scripts").mkdir(parents=True)
    return project


def _cell(cid="t1", path=None):
    return GridCell(id=cid, seed=0, prompt=0, epoch="final", run_id="old", text="x", model="m", strength=1,
                    status="done" if path else "queued", path=path)


def test_train_job_records_progress_and_result(store, pipeline, trainable, monkeypatch):
    project, seen = trainable, {}
    store.path(project, "test").mkdir()
    store.path(project, "test/t1.png").write_bytes(b"png")
    store.update(project, lambda p: p.grid.cells.append(_cell(path="test/t1.png")))

    def fake_run(store_, pipe, name, settings, on_line=None, on_replace=None, **kw):
        seen["settings"] = settings
        on_replace()  # right before the old LoRA files go
        on_line("epoch 1/2")
        on_line("steps: 50%|##| 3/6")
    monkeypatch.setattr(pl, "run_training", fake_run)
    run_id = pipeline.queue_training(project, epochs=2, dim=16, lr=1e-4)
    pipeline.train(project, run_id)
    t = store.load(project).training
    assert (t.status, t.epoch, t.step, t.total, t.dim) == ("done", 1, 3, 6, 16)
    assert (seen["settings"].epochs, seen["settings"].dim, seen["settings"].lr) == (2, 16, 1e-4)
    assert store.load(project).grid.cells == [] and not store.path(project, "test/t1.png").exists()


def test_a_training_that_cannot_start_keeps_the_grid(store, pipeline, trainable, monkeypatch):
    project = trainable
    store.update(project, lambda p: p.grid.cells.append(_cell(path="test/t1.png")))

    def fails_early(*a, **k):
        raise TrainingError("training models not found")  # before on_replace: nothing was touched
    monkeypatch.setattr(pl, "run_training", fails_early)
    pipeline.train(project, pipeline.queue_training(project, epochs=2, dim=16, lr=1e-4))
    assert store.load(project).training.status == "failed" and len(store.load(project).grid.cells) == 1


@pytest.mark.parametrize("missing", ["dataset", "environment", "backend"])
def test_queue_training_checks_what_it_needs(store, pipeline, trainable, missing):
    if missing == "dataset":
        (store.dir(trainable) / "dataset" / "dataset.toml").unlink()
    elif missing == "backend":
        store.update(trainable, lambda p: setattr(p.grid, "model", "flux1-dev.safetensors"))
    else:
        (pipeline.training_dir / "sd-scripts").rmdir()
    expected = {"dataset": "export", "environment": "setup-training", "backend": "no training backend"}[missing]
    with pytest.raises(PipelineError, match=expected):
        pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4)
    assert store.load(trainable).training.status == "idle"


@pytest.mark.parametrize("exc,status", [(TrainingError("no dataset"), "failed"),
                                        (TrainingCancelled("cancelled"), "cancelled"),
                                        (OSError("disk full"), "failed")])
def test_train_job_failure_and_cancel(store, pipeline, trainable, monkeypatch, exc, status):
    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(pl, "run_training", boom)
    pipeline.train(trainable, pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4))
    t = store.load(trainable).training
    assert t.status == status and (status != "failed" or str(exc) in t.error)


def test_cancelled_while_queued_is_skipped(store, pipeline, trainable, monkeypatch):
    monkeypatch.setattr(pl, "run_training", lambda *a, **k: pytest.fail("must not run"))
    run_id = pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4)
    store.update(trainable, lambda p: setattr(p.training, "status", "cancelled"))
    pipeline.train(trainable, run_id)
    assert store.load(trainable).training.status == "cancelled"


def test_a_stale_job_does_not_start_a_later_training(store, pipeline, trainable, monkeypatch):
    monkeypatch.setattr(pl, "run_training", lambda *a, **k: pytest.fail("must not run"))
    first = pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4)
    store.update(trainable, lambda p: setattr(p.training, "status", "cancelled"))
    pipeline.queue_training(trainable, epochs=4, dim=16, lr=1e-4)  # its own job is further back in the queue
    pipeline.train(trainable, first)
    assert store.load(trainable).training.status == "queued"


def test_train_start_failure_is_recorded(store, pipeline, trainable, monkeypatch):
    run_id = pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4)
    real_update = store.update
    calls = []

    def flaky(name, fn):
        calls.append(fn)
        if len(calls) == 1:
            raise PermissionError("project.json locked")
        return real_update(name, fn)
    monkeypatch.setattr(store, "update", flaky)
    with pytest.raises(PermissionError):
        pipeline.train(trainable, run_id)
    t = store.load(trainable).training
    assert t.status == "failed" and "locked" in t.error  # not stuck at "queued"


def test_queue_training_refuses_a_second_run(store, pipeline, trainable):
    pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4)
    with pytest.raises(PipelineError, match="already"):
        pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4)


def test_reconcile_fails_interrupted_training_and_cells(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    ids = pipeline.queue_test_grid(project)
    pipeline.render_test_cell(project, ids[0])
    store.update(project, lambda p: setattr(p.training, "status", "running"))
    pipeline.reconcile(project, online=False)
    p = store.load(project)
    assert p.training.status == "failed" and "stopped during training" in p.training.error
    assert p.grid.cell(ids[0]).status == "done"  # finished cells stay
    assert all(c.status == "failed" for c in p.grid.cells if c.id != ids[0])
    store.update(project, lambda p: setattr(p.training, "status", "queued"))
    pipeline.reconcile(project, online=False)
    assert "before the training started" in store.load(project).training.error


# ---------- Batch C review ----------
def test_changed_negative_requeues_and_is_rendered(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    pipeline.queue_test_grid(project)
    store.update(project, lambda p: setattr(p.grid, "negative", "lowres"))
    ids = pipeline.queue_test_grid(project)
    assert len(ids) == 4
    store.update(project, lambda p: setattr(p.grid, "negative", "edited after queueing"))
    pipeline.render_test_cell(project, ids[0])
    wf = fake_comfy.runs[-1]
    assert wf[find_node(wf, "IN_NEGATIVE")]["inputs"]["text"] == "lowres"  # the cell's own negative


def test_a_cell_dropped_while_rendering_leaves_no_file(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    cid = pipeline.queue_test_grid(project)[0]

    def change_seed():
        store.update(project, lambda p: setattr(p.grid, "seed", 99))
        pipeline.queue_test_grid(project)  # drops the cell that is rendering
    fake_comfy.before_queue = change_seed
    pipeline.render_test_cell(project, cid)
    assert not store.path(project, f"test/{cid}.png").exists()
    assert store.load(project).grid.cell(cid) is None


def test_locked_images_do_not_block_the_grid(store, pipeline, project, tmp_path, fake_comfy, monkeypatch):
    from pathlib import Path
    _trained(store, project, tmp_path, fake_comfy)
    for cid in pipeline.queue_test_grid(project):
        pipeline.render_test_cell(project, cid)
    real_unlink = Path.unlink

    def locked(self, missing_ok=False):
        if self.suffix == ".png":
            raise PermissionError("open in the browser")
        real_unlink(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", locked)
    store.update(project, lambda p: setattr(p.grid, "seed", 5))
    assert len(pipeline.queue_test_grid(project)) == 4  # saved although the old images could not be deleted


def test_retry_is_refused_while_training(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)
    cid = pipeline.queue_test_grid(project)[0]
    fake_comfy.fail = True
    pipeline.render_test_cell(project, cid)
    store.update(project, lambda p: setattr(p.training, "status", "queued"))
    assert pipeline.retry_test_cell(project, cid) is None


def test_convert_errors_end_on_the_cell(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy, epochs=("final",))
    (store.dir(project) / "lora" / "demochr-000004.safetensors").write_bytes(b"raw")
    pipeline.training_dir = tmp_path / "no-training-env"
    for cid in pipeline.queue_test_grid(project):
        pipeline.render_test_cell(project, cid)
    errors = {c.epoch: c.error for c in store.load(project).grid.cells}
    assert "setup-training" in errors["000004"] and errors["final"] is None


def test_render_models_cached_and_failure_tolerant(pipeline, fake_comfy):
    fake_comfy.unets = ["anima-base-v1.0.safetensors"]
    assert pipeline.render_models() == {"anima": ["anima-base-v1.0.safetensors"], "moss": []}
    fake_comfy.unets = []
    assert pipeline.render_models()["anima"] == ["anima-base-v1.0.safetensors"]  # cached for a minute
    pipeline._unets = None

    def down(node):
        raise OSError("refused")
    fake_comfy.node_info = down
    assert pipeline.render_models() == {"anima": [], "moss": []}


def test_training_refuses_an_export_with_another_rating(store, pipeline, trainable):
    store.update(trainable, lambda p: setattr(p, "rating", "nsfw"))  # dataset exported as safe (no export.json)
    with pytest.raises(PipelineError, match="export the dataset again"):
        pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4)
    (store.dir(trainable) / "dataset" / "export.json").write_text('{"rating": "nsfw"}')
    pipeline.queue_training(trainable, epochs=2, dim=16, lr=1e-4)  # matches: queued


def test_grid_refused_with_a_minor_tagged_prompt_in_an_adult_project(store, pipeline, project, tmp_path, fake_comfy):
    from chargen.pipeline import AdultsOnlyError
    _trained(store, project, tmp_path, fake_comfy)
    store.update(project, lambda p: (setattr(p, "rating", "nsfw"), p.grid.prompts.append("1girl, shota")))
    with pytest.raises(AdultsOnlyError, match="prompt 3: shota"):
        pipeline.queue_test_grid(project)
    assert store.load(project).grid.cells == []
    store.update(project, lambda p: setattr(p, "rating", "safe"))
    assert len(pipeline.queue_test_grid(project)) == 6  # the guard is for nsfw/explicit projects only


def test_a_queued_cell_fails_when_the_project_turned_unsafe_meanwhile(store, pipeline, project, tmp_path, fake_comfy):
    from chargen.models import Tag, TagCategory
    _trained(store, project, tmp_path, fake_comfy)
    (cid, *_) = pipeline.queue_test_grid(project)
    store.update(project, lambda p: (setattr(p, "rating", "explicit"),
                                     p.bible.tags.append(Tag(name="child", category=TagCategory.OTHER))))
    pipeline.render_test_cell(project, cid)
    cell = store.load(project).grid.cell(cid)
    assert cell.status == "failed" and "adults only" in cell.error and not fake_comfy.runs


# ---------- backends ----------
def _moss_trained(store, project, tmp_path, fake_comfy):
    """A MOSS run: its epochs are loaded by ComfyUI as they are (no _comfy copies)."""
    store.update(project, lambda p: setattr(p.bible, "trigger", "demochr"))
    lora = store.dir(project) / "lora"
    lora.mkdir()
    (lora / "run.json").write_text(json.dumps({"run_id": "r1", "name": "demochr", "backend": "moss",
                                               "model": "hassakuMoss2.safetensors"}))
    for stem in ("demochr-000001", "demochr"):
        (lora / f"{stem}.safetensors").write_bytes(b"lora")
    fake_comfy.folders = {"loras": [str(tmp_path / "loras")]}

    def setup(p):
        p.grid.prompts = ["1girl, demochr"]
        p.grid.model = "hassakuMoss2.safetensors"
    store.update(project, setup)


def test_a_moss_lora_renders_with_the_moss_template(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)
    ids = pipeline.queue_test_grid(project)
    assert len(ids) == 2
    pipeline.render_test_cell(project, ids[0])
    cell = store.load(project).grid.cell(ids[0])
    assert cell.status == "done", cell.error
    wf = fake_comfy.runs[-1]
    assert "EmptyFlux2LatentImage" in {n["class_type"] for n in wf.values()}
    assert wf[find_node(wf, "IN_LORA")]["inputs"]["lora_name"].endswith("demochr-000001.safetensors")


def test_grid_refuses_a_model_of_another_backend(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)
    store.update(project, lambda p: setattr(p.grid, "model", "anima-base-v1.0.safetensors"))
    with pytest.raises(PipelineError, match="trained on MOSS-Image"):
        pipeline.queue_test_grid(project)
    store.update(project, lambda p: setattr(p.grid, "model", "flux1-dev.safetensors"))
    with pytest.raises(PipelineError, match="trained on MOSS-Image"):
        pipeline.queue_test_grid(project)


def test_an_anima_run_takes_any_anima_model_and_refuses_others(store, pipeline, project, tmp_path, fake_comfy):
    _trained(store, project, tmp_path, fake_comfy)  # run.json from before backends: Anima
    store.update(project, lambda p: setattr(p.grid, "model", "hassakuAnima_v13.safetensors"))
    assert pipeline.queue_test_grid(project)
    store.update(project, lambda p: setattr(p.grid, "model", "hassakuMoss2.safetensors"))
    with pytest.raises(PipelineError, match="trained on Anima"):
        pipeline.queue_test_grid(project)


@pytest.mark.parametrize("backend", ["flux", ["moss"]])
def test_a_run_of_an_unknown_backend_is_refused(store, pipeline, project, tmp_path, fake_comfy, backend):
    _trained(store, project, tmp_path, fake_comfy)
    store.update(project, lambda p: setattr(p.grid, "model", "anima-base-v1.0.safetensors"))
    ids = pipeline.queue_test_grid(project)
    lora = store.dir(project) / "lora"
    (lora / "run.json").write_text(json.dumps({"run_id": "r1", "name": "demochr", "backend": backend}))
    run, epochs = pipeline.lora_run(project)  # the Test page still lists the files
    assert epochs
    with pytest.raises(PipelineError, match="unknown backend"):
        pipeline.queue_test_grid(project)
    pipeline.render_test_cell(project, ids[0])
    cell = store.load(project).grid.cell(ids[0])
    assert cell.status == "failed" and "unknown backend" in cell.error and not fake_comfy.runs


def test_use_model_swaps_only_a_default_negative(store, pipeline, project):
    from chargen import backends
    store.update(project, lambda p: (setattr(p.grid, "model", "anima-base-v1.0.safetensors"),
                                     setattr(p.grid, "negative", backends.ANIMA.negative)))
    pipeline.use_model(project, "hassakuMoss2.safetensors")
    g = store.load(project).grid
    assert (g.model, g.negative) == ("hassakuMoss2.safetensors", backends.MOSS.negative)
    store.update(project, lambda p: setattr(p.grid, "negative", "my own"))
    pipeline.use_model(project, "anima-base-v1.0.safetensors")
    assert store.load(project).grid.negative == "my own"
    with pytest.raises(PipelineError, match="no training backend"):
        pipeline.use_model(project, "flux1-dev.safetensors")


def test_training_on_another_model_switches_the_grid(store, pipeline, trainable, monkeypatch):
    from chargen import backends
    seen = {}
    monkeypatch.setattr(pl, "run_training", lambda s, p, n, settings, **k: seen.setdefault("settings", settings))
    store.update(trainable, lambda p: (setattr(p.grid, "model", "anima-base-v1.0.safetensors"),
                                       setattr(p.grid, "negative", backends.ANIMA.negative)))
    run_id = pipeline.queue_training(trainable, epochs=4, dim=16, lr=1e-4, model="hassakuMoss2.safetensors")
    p = store.load(trainable)
    assert (p.training.model, p.training.save_every) == ("hassakuMoss2.safetensors", 1)
    assert (p.grid.model, p.grid.negative) == ("hassakuMoss2.safetensors", backends.MOSS.negative)
    pipeline.train(trainable, run_id)
    s = seen["settings"]
    assert (s.model, s.save_every, s.epochs) == ("hassakuMoss2.safetensors", 1, 4)


def test_queue_training_refuses_a_model_without_backend(store, pipeline, trainable):
    with pytest.raises(PipelineError, match="no training backend for flux"):
        pipeline.queue_training(trainable, epochs=4, dim=16, lr=1e-4, model="flux.safetensors")
    assert store.load(trainable).training.status == "idle"



def test_queue_training_refuses_missing_model_files(store, pipeline, trainable, fake_comfy, tmp_path):
    (tmp_path / "vae").mkdir()
    fake_comfy.folders = {"vae": [str(tmp_path / "vae")]}  # ComfyUI answers, without the MOSS files
    model = store.load(trainable).grid.model
    with pytest.raises(PipelineError, match="DIT, TE, VAE"):
        pipeline.queue_training(trainable, epochs=4, dim=16, lr=1e-4, model="hassakuMoss2.safetensors")
    p = store.load(trainable)
    assert p.training.status == "idle" and p.grid.model == model  # nothing switched


# ---------- the chosen epoch ----------
def test_choose_an_epoch_records_the_run(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)
    pipeline.choose_lora(project, "000001", 0.8)
    c = store.load(project).lora
    assert (c.run_id, c.epoch, c.backend, c.model, c.strength, c.trigger) == (
        "r1", "000001", "moss", "hassakuMoss2.safetensors", 0.8, "demochr")
    path, problem = pipeline.chosen_lora(project)
    assert problem is None and path.name == "demochr-000001.safetensors"


def test_a_chosen_epoch_of_an_older_training_is_reported(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)
    pipeline.choose_lora(project, "final", 1.0)
    (store.dir(project) / "lora" / "run.json").write_text(json.dumps({"run_id": "r2", "name": "demochr",
                                                                      "backend": "moss"}))
    assert pipeline.chosen_lora(project) == (None, "chosen from an older training: choose an epoch again")


def test_a_chosen_epoch_whose_file_is_gone_is_reported(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)
    pipeline.choose_lora(project, "000001", 1.0)
    (store.dir(project) / "lora" / "demochr-000001.safetensors").unlink()
    assert pipeline.chosen_lora(project)[1] == "the chosen epoch's file is missing (epoch 1)"


def test_nothing_chosen_and_bad_choices(store, pipeline, project, tmp_path, fake_comfy):
    assert pipeline.chosen_lora(project) == (None, "no epoch chosen on the Test page")
    with pytest.raises(PipelineError, match="no trained LoRA"):
        pipeline.choose_lora(project, "final", 1.0)
    _moss_trained(store, project, tmp_path, fake_comfy)
    with pytest.raises(PipelineError, match="no epoch 000009"):
        pipeline.choose_lora(project, "000009", 1.0)
    store.update(project, lambda p: setattr(p.training, "status", "running"))
    with pytest.raises(PipelineError, match="training"):
        pipeline.choose_lora(project, "final", 1.0)
    assert store.load(project).lora is None


def test_an_unconverted_anima_epoch_is_rendered_first(store, pipeline, project, tmp_path, fake_comfy):
    """Training converts every epoch; a missing copy (an old run) is made by the grid on the worker, never here."""
    _trained(store, project, tmp_path, fake_comfy)
    lora = store.dir(project) / "lora"
    (lora / "demochr-000002_comfy.safetensors").unlink()
    (lora / "demochr-000002.safetensors").write_bytes(b"raw")
    with pytest.raises(PipelineError, match="render this epoch in the grid first"):
        pipeline.choose_lora(project, "000002", 1.0)
    pipeline.choose_lora(project, "final", 1.0)
    assert pipeline.chosen_lora(project)[0].name == "demochr_comfy.safetensors"


def test_a_page_of_an_older_training_cannot_choose(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)
    with pytest.raises(PipelineError, match="trained again since this page was loaded"):
        pipeline.choose_lora(project, "final", 1.0, run_id="r0")
    pipeline.choose_lora(project, "final", 1.0, run_id="r1")
    assert store.load(project).lora.run_id == "r1"


def test_the_trigger_is_the_trained_one(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)
    run = json.loads((store.dir(project) / "lora" / "run.json").read_text())
    (store.dir(project) / "lora" / "run.json").write_text(json.dumps(run | {"trigger": "demochr"}))
    store.update(project, lambda p: setattr(p.bible, "trigger", "renamed"))
    pipeline.choose_lora(project, "final", 1.0)
    assert store.load(project).lora.trigger == "demochr"


def test_a_renamed_trigger_without_a_recorded_one_is_refused(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)  # run.json without "trigger" (trained before it was kept)
    store.update(project, lambda p: setattr(p.bible, "trigger", "renamed"))
    with pytest.raises(PipelineError, match="trigger changed"):
        pipeline.choose_lora(project, "final", 1.0)


def test_a_training_that_replaced_the_run_meanwhile_is_refused(store, pipeline, project, tmp_path, fake_comfy,
                                                               monkeypatch):
    _moss_trained(store, project, tmp_path, fake_comfy)
    lora = store.dir(project) / "lora"
    real = pipeline.store.update

    def update(name, fn):  # a training replaced run.json between the checks and the save
        (lora / "run.json").write_text(json.dumps({"run_id": "r2", "name": "demochr", "backend": "moss"}))
        return real(name, fn)
    monkeypatch.setattr(pipeline.store, "update", update)
    with pytest.raises(PipelineError, match="trained again"):
        pipeline.choose_lora(project, "final", 1.0)
    assert store.load(project).lora is None


def test_chosen_lora_takes_a_loaded_project(store, pipeline, project, tmp_path, fake_comfy):
    _moss_trained(store, project, tmp_path, fake_comfy)
    pipeline.choose_lora(project, "000001", 1.0)
    p = store.load(project)
    assert pipeline.chosen_lora(project, p)[0].name == "demochr-000001.safetensors"


def test_a_hand_edited_epoch_key_is_rejected():
    from chargen.models import ChosenLora
    with pytest.raises(ValueError):
        ChosenLora(run_id="r", epoch="../x", backend="moss", model="m", trigger="t")
