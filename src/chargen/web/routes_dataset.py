"""The Dataset page (design 2026-12-09): the meter, the items, references and imports, top up, train."""
import logging

from fastapi import File, HTTPException, Request, UploadFile
from pydantic import ValidationError
from fastapi.concurrency import run_in_threadpool

from ..dataset import FEATURES, MAX_ROUNDS, meter, pending, reference_limit, set_references, target_of, trust
from ..export import dataset_items
from ..pipeline import PipelineError
from .app import MAX_IMPORT, registrar
from .routes_shots import submit_opinion

log = logging.getLogger("chargen.web")

SMALL = 512  # short side under this: flagged "too small for training", kept (flag, don't drop)


def train_if_full(pipeline, worker, name: str) -> None:
    """After any change to the dataset: queue its training when the change filled the meter and "train when full"
    is on (once per fill: Pipeline.dataset_filled)."""
    if pipeline.dataset_filled(name):
        worker.submit(f"{name}: train dataset", pipeline.finish_dataset, name)


def has_jobs(worker, name: str) -> bool:
    """A job of this project is queued or running (the page refreshes only for its own work)."""
    jobs = worker.jobs() if callable(getattr(worker, "jobs", None)) else []
    running = getattr(worker, "current_job", None)
    return any(getattr(j, "project", None) == name for j in [*jobs, running] if j is not None)


@registrar
def register(app, store, pipeline, worker, render, go, load):
    @app.get("/p/{name}/dataset")
    def dataset_page(request: Request, name: str, added: int | None = None, replanned: int | None = None):
        return page(request, name, added=added, replanned=replanned)

    def page(request: Request, name: str, added: int | None = None, error: str | None = None, status: int = 200, **ctx):
        p = load(name)
        refs = set(p.input_images)
        items = []
        for s in dataset_items(p):
            rel = s.approved_path()
            items.append({"shot": s, "rel": rel, "ref": rel in refs,
                          "badge": "imported" if s.imported else "sheet" if s.panel else "generated"})
        untagged = any(s.imported and not s.candidate(s.approved).tags for s in p.shots if s.approved)
        busy = p.busy() or p.dataset_queued or p.plan_fit.queued or has_jobs(worker, name)  # renders, the tagger, a training
        response = render(request, "dataset.html", p=p, m=meter(p), items=items, pending=len(pending(p)),
                      ref_limit=reference_limit(p), busy=busy, error=error or p.dataset_error,
                      message=None if added is None else f"added {added} image{'' if added == 1 else 's'}",
                      small=SMALL, untagged=untagged, trust=trust(p), max_rounds=MAX_ROUNDS,
                      refs_locked=p.kind == "concept" and any(x.candidates for x in p.panels), **ctx)
        response.status_code = status
        return response
    app.state.card_pages["dataset"] = page

    @app.post("/p/{name}/dataset/{sid}/remove")
    def dataset_remove(name: str, sid: str):
        """An imported image is deleted for good (not a reference: the edits copy those); a generated one or a sheet
        panel is rejected, as on the review page (which can unreject it)."""
        def apply(p):
            s = next((x for x in p.shots if x.id == sid), None)
            if s is None:
                raise HTTPException(404, "no such image")
            if not s.imported:
                s.rejected = True
                return None
            if s.approved_path() in p.input_images:
                raise HTTPException(409, "this image is a reference: choose other references first")
            p.shots.remove(s)
            return s.approved_path()
        load(name)
        rel = store.update(name, apply)
        if rel:
            try:
                store.path(name, rel).unlink(missing_ok=True)
            except OSError:  # open elsewhere (Windows): the item is gone already; the file stays behind
                log.warning("could not delete %s/%s", name, rel, exc_info=True)
        train_if_full(pipeline, worker, name)
        return go(f"/p/{name}/dataset")

    @app.post("/p/{name}/dataset/references")
    async def dataset_references(request: Request, name: str):
        ids = [str(x) for x in (await request.form()).getlist("ref")]

        def apply(p):
            if p.source != "import":
                raise HTTPException(400, "only imported datasets choose references")
            if p.kind == "concept" and any(x.candidates for x in p.panels):
                raise HTTPException(409, "the concept sheet was drawn from the current references")
            try:
                set_references(p, ids)
            except ValueError as e:
                raise HTTPException(400, str(e))
        load(name)
        await run_in_threadpool(store.update, name, apply)
        return go(f"/p/{name}/dataset")

    @app.post("/p/{name}/dataset/import")
    async def dataset_import(name: str, image: list[UploadFile] = File(...)):
        load(name)
        image = [f for f in image if f.filename]
        if not image or len(image) > MAX_IMPORT:
            raise HTTPException(400, f"add 1-{MAX_IMPORT} images per upload")
        files = [(f.filename, f.file) for f in image]  # read one at a time in the store, never all at once
        try:
            new, _ = await run_in_threadpool(store.add_imports, name, files)  # skipped: Project.import_skipped
        except ValueError as e:
            raise HTTPException(400, str(e))
        if new:  # the tagger's reading may be what fills the coverage rules: check after it
            worker.submit(f"{name}: read imported images", pipeline.tag_imports, name)
            worker.submit(f"{name}: train when full", pipeline.train_when_full, name)
        return go(f"/p/{name}/dataset?added={len(new)}")

    @app.post("/p/{name}/dataset/retag")
    def dataset_retag(name: str):
        if load(name).source != "import":
            raise HTTPException(400, "only imported datasets have images to read")
        worker.submit(f"{name}: read imported images", pipeline.tag_imports, name)
        worker.submit(f"{name}: train when full", pipeline.train_when_full, name)
        return go(f"/p/{name}/dataset")

    @app.post("/p/{name}/dataset/topup")
    async def dataset_topup(request: Request, name: str):
        load(name)
        force = bool((await request.form()).get("force"))
        try:
            pairs = await run_in_threadpool(pipeline.top_up, name, force)
        except PipelineError as e:  # the page, with the reason (not ready, nothing missing, too many rounds)
            return await run_in_threadpool(page, request, name, None, f"Top up refused: {e}", 409)
        if load(name).kind == "concept":  # interactions: every portrait first, one Anima load (as shots_generate)
            worker.submit(f"{name}: portraits", pipeline.render_portraits, name, list(dict.fromkeys(s for s, _ in pairs)))
        for sid, cid in pairs:
            worker.submit(f"{name}: shot {sid}", pipeline.render_shot, name, sid, cid)
        submit_opinion(worker, pipeline, name, list(dict.fromkeys(s for s, _ in pairs)))
        return go(f"/p/{name}/review")

    @app.post("/p/{name}/dataset/train")
    def dataset_train(name: str):
        load(name)
        try:
            pipeline.queue_dataset_job(name)  # atomic: a double click queues one job
        except PipelineError as e:
            raise HTTPException(409, str(e))
        worker.submit(f"{name}: train dataset", pipeline.finish_dataset, name)
        return go(f"/p/{name}/dataset")  # a refusal shows here (dataset_error); the page links the training

    @app.post("/p/{name}/dataset/target")
    async def dataset_target(request: Request, name: str):
        """The meter's target: images, a minimum per coverage rule (the kind's defaults for those left out), and
        "train when full". "Back to the defaults" clears all three."""
        form = await request.form()
        load(name)
        if form.get("action") == "defaults":
            def reset(p):
                p.options.target.min_images = p.options.target.rules = None
                p.options.target.train_when_full = False
            await run_in_threadpool(store.update, name, reset)
            return go(f"/p/{name}/dataset")
        try:
            min_images = int(form["min_images"]) if str(form.get("min_images", "")).strip() else None
            rules = {k[5:]: int(v) for k, v in form.items() if k.startswith("rule_") and str(v).strip()}
        except ValueError:
            raise HTTPException(400, "the target takes whole numbers")
        if unknown := sorted(set(rules) - set(FEATURES)):
            raise HTTPException(400, f"unknown coverage rule: {', '.join(unknown)}")

        def apply(p):
            t = p.options.target
            t.min_images = min_images
            if rules:
                t.rules = {**target_of(p)[1], **rules}
            t.train_when_full = "train_when_full" in form  # each assignment is validated (1-500, rule names)
        try:
            await run_in_threadpool(store.update, name, apply)
        except ValidationError as e:
            raise HTTPException(400, f"invalid target: {e.errors()[0]['msg']}")
        await run_in_threadpool(train_if_full, pipeline, worker, name)
        return go(f"/p/{name}/dataset")
