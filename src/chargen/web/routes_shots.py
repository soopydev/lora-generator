import random

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from ..pipeline import PipelineError
from ..kinds import kind_of
from .app import registrar


def queue_shot(store, pipeline, worker, name: str, shot_id: str) -> None:
    n = store.load(name).options.candidates_per_shot
    for cid in pipeline.queue_candidates(name, ("shot", shot_id), n):
        worker.submit(f"{name}: shot {shot_id}", pipeline.render_shot, name, shot_id, cid)
    submit_opinion(worker, pipeline, name, [shot_id])


def opinion_jobs(worker, pipeline, name: str, running: bool = False) -> list:
    jobs = worker.jobs() if callable(getattr(worker, "jobs", None)) else []
    if running and (job := getattr(worker, "current_job", None)) is not None:
        jobs = [*jobs, job]
    return [j for j in jobs if j.fn == pipeline.second_opinion and j.project == name]


def submit_opinion(worker, pipeline, name: str, sids: list[str] | None) -> None:
    """Queue the second opinion on these shots (None: all) behind every waiting job. One still waiting is merged into it:
    the AI's model is loaded once for all of them, not between the images."""
    for j in opinion_jobs(worker, pipeline, name):
        if worker.cancel(j.id):
            sids = None if sids is None or j.args[1] is None else list(dict.fromkeys([*j.args[1], *sids]))
    getattr(worker, "submit_late", worker.submit)(f"{name}: second opinion", pipeline.second_opinion, name, sids)


@registrar
def register(app, store, pipeline, worker, render, go, load):
    @app.get("/p/{name}/shots")
    def shots_page(request: Request, name: str, replanned: int | None = None):
        return page(request, name, replanned=replanned)

    def page(request: Request, name: str, **ctx):
        if (p := load(name)).source == "lora":  # its top-ups plan the shots (design 2026-12-13)
            return go(f"/p/{name}/dataset")
        return render(request, "shots.html", p=p, warn_borderline=True, **ctx)
    app.state.card_pages["shots"] = page

    def edit_shot(name: str, sid: str, change, allow_rendered: bool) -> None:
        """Apply change(p, shot) under the store lock. 404: unknown shot; 400: a sheet panel (changed on the
        sheet page); 409: the shot is rendering, or (unless allow_rendered) already has images, which would
        otherwise be filed under a plan they were not made for."""
        def apply(p):
            shot = next((s for s in p.shots if s.id == sid), None)
            if shot is None:
                raise HTTPException(404, "no such shot")
            if shot.panel is not None:
                raise HTTPException(400, "sheet panels are changed on the sheet page")
            if shot.imported:
                raise HTTPException(400, "imported images are managed on the dataset page")
            if shot.busy():
                raise HTTPException(409, "this shot is still rendering; wait until it is done")
            if shot.candidates and not allow_rendered:
                raise HTTPException(409, "this shot already has images: regenerate it on the review page, "
                                         "or delete it and add a new one")
            change(p, shot)
        store.update(name, apply)  # an exception in apply means nothing is saved

    @app.post("/p/{name}/shots/generate")
    def shots_generate(name: str):
        if load(name).source == "lora":  # it would skip the probe
            raise HTTPException(409, "a translated LoRA has no shot list: the Dataset page tops it up")
        pairs = pipeline.queue_new_shots(name)  # atomic: a double click queues each shot once
        if pairs and load(name).kind == "concept":  # interactions: every portrait first, one Anima load
            worker.submit(f"{name}: portraits", pipeline.render_portraits, name, [sid for sid, _ in pairs])
        for sid, cid in pairs:
            worker.submit(f"{name}: shot {sid}", pipeline.render_shot, name, sid, cid)
        if pairs:
            submit_opinion(worker, pipeline, name, list(dict.fromkeys(s for s, _ in pairs)))
        return go(f"/p/{name}/review")

    @app.post("/p/{name}/shots/reroll")
    def shots_reroll(name: str):
        load(name)
        try:
            pipeline.reroll_shot_list(name)
        except PipelineError as e:
            raise HTTPException(409, str(e))
        return go(f"/p/{name}/shots")

    @app.post("/p/{name}/shots/add")
    def shots_add(name: str):
        load(name)
        store.update(name, lambda p: kind_of(p).fill_shot(p, None, None, None))
        return go(f"/p/{name}/shots")

    @app.post("/p/{name}/shots/{sid}/cast")
    def shots_recast(name: str, sid: str):
        """Draw new people for a concept shot that has no images yet."""
        if load(name).kind != "concept":
            raise HTTPException(400, "only concept shots have a cast")

        def change(p, shot):
            kind_of(p).deal(p, [shot], random.random())
        edit_shot(name, sid, change, allow_rendered=False)
        return go(f"/p/{name}/shots")

    @app.post("/p/{name}/shots/{sid}/delete")
    def shots_delete(name: str, sid: str):
        load(name)
        edit_shot(name, sid, lambda p, shot: p.shots.remove(shot), allow_rendered=True)
        return go(f"/p/{name}/shots")

    @app.post("/p/{name}/shots/{sid}")
    async def shots_update(request: Request, name: str, sid: str):
        p = load(name)
        axes = kind_of(p).axes(p)
        form = await request.form()
        # a single-value axis (an action's pose) is not on the form
        values = {axis: str(form.get(axis) or (next(iter(axes[axis])) if len(axes[axis]) == 1 else ""))
                  for axis in axes}
        bad = [a for a, v in values.items() if v not in axes[a]]
        if bad:
            raise HTTPException(400, f"invalid value for {', '.join(bad)}")

        def change(p, s):
            for axis, v in values.items():
                setattr(s, axis, v)
            if p.kind == "character":  # concepts: the concept or the cast decides the clothing
                s.outfit = str(form.get("outfit", "")).strip() or None
            s.style = str(form.get("style", "")).strip() or None
        await run_in_threadpool(edit_shot, name, sid, change, False)
        return go(f"/p/{name}/shots")
