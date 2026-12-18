"""Test step: train the exported dataset, then compare its epochs on a prompt grid."""
import re
from collections import deque

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from .. import backends, training
from ..captions import has_trigger, normalize_trigger
from ..kinds import kind_of
from ..models import LoraGrid, TrainRun
from ..lora_grid import epoch_label
from ..pipeline import PipelineError, switch_model
from ..rating import RATINGS, quality
from .app import registrar

ACTIONS = {"save", "render", "reset"}


def _clean(text) -> str:
    return " ".join(str(text).split())


_QUALITY = re.compile("^(?:" + "|".join(re.escape(quality(r)) for r in RATINGS) + "), ")


def short_prompt(text: str) -> str:
    """A grid row label: the prompt without the quality tags every suggestion starts with."""
    return _QUALITY.sub("", text, count=1)


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def log_tail(name: str, n: int = 14) -> str:
        try:
            with open(store.dir(name) / "lora" / "train.log", encoding="utf-8", errors="replace") as f:
                return "".join(deque(f, maxlen=n))
        except OSError:
            return ""

    def page(request: Request, name: str, error: str | None = None):
        p = load(name)
        # Suggestions are shown, not saved: they depend on the trigger and the dataset, which may not exist yet.
        # They are saved with the form (save / render).
        prompts = p.grid.prompts or kind_of(p).suggest_prompts(p)
        trigger = normalize_trigger(p.bible.trigger)
        no_trigger = bool(trigger) and bool(p.grid.prompts) and not any(
            has_trigger(t, trigger) for t in p.grid.prompts)
        run, epochs = pipeline.lora_run(name)
        by = pipeline.render_models()
        listed = any(by.values())  # ComfyUI down: no claim either way about a model it does not list
        missing = listed and not any(p.grid.model in ms for ms in by.values())

        def options(b) -> list[tuple[str, bool]]:
            """The backend's models; the grid's model kept selectable, marked when ComfyUI does not list it."""
            ms = [(m, False) for m in by.get(b.key, [])]
            if backends.for_model(p.grid.model) is b and p.grid.model not in by.get(b.key, []):
                ms.insert(0, (p.grid.model, missing))
            return ms
        train_groups = [(b, options(b)) for b in backends.BACKENDS.values()]
        trained = backends.BACKENDS.get(run["backend"]) if run else None
        # the grid form: only models of the backend the LoRA was trained on (all before the first training)
        models = [m for b, ms in train_groups if trained is None or b is trained for m in ms]
        if not any(m == p.grid.model for m, _ in models):  # another backend's (a training on it was queued), or
            models.insert(0, (p.grid.model, missing))  # a model without backend: shown so it can be changed
        # the train form: the last run's values when it trained the grid's backend, else that backend's defaults
        current = backends.for_model(p.grid.model) or backends.ANIMA
        t = p.training
        last = backends.for_model(t.model or backends.ANIMA.default_model)
        values = ({"epochs": t.epochs, "dim": t.dim, "lr": t.lr} if t.status != "idle" and last is current
                  else {"epochs": current.defaults.epochs, "dim": current.defaults.dim, "lr": current.defaults.lr})
        chosen_problem = pipeline.chosen_lora(name, p)[1] if p.lora else None
        cells = {(c.prompt, c.epoch): c for c in p.grid.cells}
        busy = p.training.active() or any(c.status == "queued" for c in [*p.grid.cells, *p.grid.originals])
        current_originals = {c.id for c in pipeline.originals_todo(p)[0]}
        return render(request, "lora.html", p=p, run=run, short_prompt=short_prompt, epochs=epochs, cells=cells,
                      models=models, train_groups=train_groups, train_values=values, trained=trained,
                      chosen=p.lora if p.lora and not chosen_problem else None, chosen_problem=chosen_problem,
                      busy=busy, prompts=prompts, suggested=not p.grid.prompts, no_trigger=no_trigger,
                      trigger=trigger, log_tail=log_tail(name), error=error, epoch_label=epoch_label,
                      originals={c.prompt: c for c in p.grid.originals}, current_originals=current_originals,
                      dataset=(store.dir(name) / "dataset" / "dataset.toml").exists(),
                      env_ready=(pipeline.training_dir / "sd-scripts").exists())

    def queue_cells(name: str, ids: list[str]) -> None:
        for cid in ids:
            worker.submit(f"{name}: test {cid}", pipeline.render_test_cell, name, cid)

    @app.get("/p/{name}/test")
    def test_page(request: Request, name: str):
        return page(request, name)

    @app.post("/p/{name}/test")
    async def test_save(request: Request, name: str):
        load(name)
        form = await request.form()
        action = str(form.get("action", "save"))
        if action not in ACTIONS:
            raise HTTPException(400, f"unknown action {action!r}")
        if action == "reset":  # needs none of the fields (they may be half-typed)
            await run_in_threadpool(store.update, name, lambda p: setattr(p.grid, "prompts", kind_of(p).suggest_prompts(p)))
            return go(f"/p/{name}/test")
        try:  # validate before touching the project: a bad field must not half-apply
            fields = LoraGrid(prompts=[_clean(t) for t in form.getlist("prompt") if str(t).strip()],
                              negative=_clean(form.get("negative", "")), model=_clean(form.get("model", "")),
                              strength=form.get("strength", 1.0), seed=form.get("seed", 0))
        except ValidationError as e:
            raise HTTPException(400, f"invalid settings: {e.errors()[0]['loc'][0]}: {e.errors()[0]['msg']}")
        if not fields.prompts:  # rendering an empty grid would delete every image
            raise HTTPException(400, "keep at least one prompt (or reset to the suggestions)")

        def apply(p):
            g = p.grid
            model = fields.model or g.model
            if model != g.model and p.training.active():  # the queued training renders its reg images with it
                raise PipelineError("a training is queued or running: change the base model when it is done")
            g.prompts, g.negative, g.strength, g.seed = fields.prompts, fields.negative, fields.strength, fields.seed
            if model != g.model:
                if backends.for_model(model) is None:
                    g.model = model
                else:
                    switch_model(p, model)  # a default negative follows the model's backend
        try:
            await run_in_threadpool(store.update, name, apply)
        except PipelineError as e:
            raise HTTPException(409, str(e))
        if action == "render":
            try:
                ids = await run_in_threadpool(pipeline.queue_test_grid, name)
            except PipelineError as e:
                return await run_in_threadpool(page, request, name, str(e))
            queue_cells(name, ids)
        return go(f"/p/{name}/test")

    @app.post("/p/{name}/test/{cid}/retry")
    def test_retry(name: str, cid: str):
        load(name)
        if pipeline.retry_test_cell(name, cid):
            queue_cells(name, [cid])
        return go(f"/p/{name}/test")

    @app.post("/p/{name}/train")
    async def train_start(request: Request, name: str):
        load(name)
        form = await request.form()
        model = _clean(form.get("model", "")) or load(name).grid.model
        if (backend := backends.for_model(model)) is None:
            raise HTTPException(400, f"no training backend for {model}: choose an Anima or MOSS-Image base model")
        d = backend.defaults  # for fields left out
        try:
            run = TrainRun(epochs=form.get("epochs") or d.epochs, dim=form.get("dim") or d.dim,
                           lr=form.get("lr") or d.lr)
        except ValidationError as e:
            raise HTTPException(400, f"invalid training settings: {e.errors()[0]['loc'][0]}: {e.errors()[0]['msg']}")
        try:
            run_id = await run_in_threadpool(pipeline.queue_training, name, run.epochs, run.dim, run.lr,
                                             bool(form.get("reg")), model)
        except PipelineError as e:
            raise HTTPException(409, str(e))
        worker.submit(f"{name}: train", pipeline.train, name, run_id)
        return go(f"/p/{name}/test")

    @app.post("/p/{name}/lora/choose")
    async def lora_choose(request: Request, name: str):
        """ "use this epoch": the epoch scenes (and later the library) use, with its strength."""
        load(name)
        form = await request.form()
        try:
            strength = float(form.get("strength", 1.0))
        except (TypeError, ValueError):
            strength = -1.0
        if not 0 <= strength <= 2:
            raise HTTPException(400, "strength must be a number from 0 to 2")
        try:
            await run_in_threadpool(pipeline.choose_lora, name, str(form.get("epoch", "")), strength,
                                    form.get("run_id"))
        except PipelineError as e:
            raise HTTPException(409, str(e))
        return go(f"/p/{name}/test")

    @app.post("/p/{name}/train/cancel")
    def train_cancel(name: str):
        load(name)

        def apply(p):
            if p.training.status == "queued":  # the worker skips it when it gets there
                p.training.status = "cancelled"
        store.update(name, apply)
        training.cancel(name)  # starting or running: killed; Pipeline.train records "cancelled"
        return go(f"/p/{name}/test")
