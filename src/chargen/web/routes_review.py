from fastapi import File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from ..concept_prompts import is_interaction, is_pov
from ..concept_vocab import pool_values
from ..coverage import CAST_DIMS, coverage, warnings
from ..models import Stage, TagChange
from ..pipeline import PipelineError
from ..rating import ADULT_ONLY, item_minor_tags
from ..kinds import kind_of
from .app import registrar
from .routes_dataset import train_if_full
from ..vision import doubts, opinion_notes
from .routes_shots import opinion_jobs, queue_shot, submit_opinion


@registrar
def register(app, store, pipeline, worker, render, go, load):
    back = lambda name: go(f"/p/{name}/review")

    def need_shot(name: str, sid: str, generated_only: bool = False):
        shot = next((s for s in load(name).shots if s.id == sid), None)  # load(): 404 for unknown projects
        if shot is None:
            raise HTTPException(404, "no such shot")
        if generated_only and shot.panel is not None:
            raise HTTPException(400, "sheet panels are changed on the sheet page")
        if generated_only and shot.imported:
            raise HTTPException(400, "imported images are managed on the dataset page")
        return shot

    def run(fn, *args):
        """Map a shot deleted between the check and the write (KeyError) to 404."""
        try:
            return fn(*args)
        except KeyError:
            raise HTTPException(404, "no such shot")

    def queue_captions(name: str, sid: str | None = None, only_missing: bool = True) -> None:
        for shot_id in pipeline.queue_captions(name, sid, only_missing):
            worker.submit(f"{name}: caption {shot_id}", pipeline.caption_shot, name, shot_id)

    def recaption_if_captioning(name: str, sid: str) -> None:
        # approve() cleared the caption of the previous image; captions already started: caption the new one
        if load(name).stage in (Stage.CAPTIONS, Stage.DONE):
            queue_captions(name, sid)

    @app.get("/p/{name}/review")
    def review_page(request: Request, name: str):
        p = load(name)
        cov = coverage(p)
        approved = sum(1 for s in p.shots if not s.rejected and s.approved_path())
        warns = warnings(cov, p)
        if p.rating in ADULT_ONLY and (minors := [s.id for s in p.shots if not s.rejected and s.approved_path()
                                                  and item_minor_tags(p, s)]):
            warns.append(f"{len(minors)} approved image{'s' if len(minors) > 1 else ''} read as a minor, so the "
                         f"export is refused: {', '.join(minors)}")
        asking = bool(opinion_jobs(worker, pipeline, name, running=True))
        unasked = sum(1 for s in p.shots if not s.rejected for c in s.candidates if c.status == "done" and doubts(p, s, c, again=True))
        return render(request, "review.html", p=p, busy=p.busy() or asking, cov=cov, warns=warns, approved=approved,
                      pool_values=pool_values, asking=asking, unasked=unasked, opinion_notes=opinion_notes)

    @app.post("/p/{name}/review/opinions")
    def review_opinions(name: str):
        load(name)
        submit_opinion(worker, pipeline, name, None)
        return back(name)

    @app.post("/p/{name}/review/{sid}/add-tag/{cid}")
    async def review_add_tag(request: Request, name: str, sid: str, cid: str):
        """Accept the AI's reading: it sees a tag the tagger missed."""
        need_shot(name, sid)
        try:
            fix = TagChange(op="add", tag=str((await request.form()).get("tag", "")))
            await run_in_threadpool(run, pipeline.fix_image, name, sid, fix, cid)
        except ValidationError:
            raise HTTPException(400, "enter exactly one tag")
        except PipelineError as e:
            raise HTTPException(409, str(e))
        await run_in_threadpool(train_if_full, pipeline, worker, name)
        return back(name)

    @app.post("/p/{name}/review/{sid}/pick/{cid}")
    def review_pick(name: str, sid: str, cid: str):
        need_shot(name, sid)
        try:
            run(pipeline.approve, name, ("shot", sid), cid)
        except PipelineError as e:
            raise HTTPException(400, str(e))
        recaption_if_captioning(name, sid)
        train_if_full(pipeline, worker, name)
        return back(name)

    @app.post("/p/{name}/review/{sid}/reject")
    def review_reject(name: str, sid: str):
        need_shot(name, sid)

        def apply(p):
            s = p.shot(sid)
            s.rejected = not s.rejected
        run(store.update, name, apply)
        train_if_full(pipeline, worker, name)
        return back(name)

    @app.post("/p/{name}/review/{sid}/regenerate")
    async def review_regenerate(request: Request, name: str, sid: str):
        need_shot(name, sid, generated_only=True)
        form = await request.form()
        override = str(form.get("prompt_override", "")).strip() or None
        await run_in_threadpool(run, store.update, name, lambda p: setattr(p.shot(sid), "prompt_override", override))
        await run_in_threadpool(run, queue_shot, store, pipeline, worker, name, sid)
        return back(name)

    @app.post("/p/{name}/review/{sid}/person/{n}/redraw")
    def review_redraw_person(name: str, sid: str, n: int):
        """Draw pool person n of an interaction shot again (a new portrait: Person.take) and regenerate the shot."""
        need_shot(name, sid, generated_only=True)
        pipeline.adults_only(name)  # before the take is bumped: a refused redraw changes nothing

        def apply(p):
            s = p.shot(sid)
            if not 1 <= n <= len(s.cast):
                raise HTTPException(404, "no such person")
            person = s.cast[n - 1]
            if s.busy():  # its queued candidates would show two different people
                raise HTTPException(409, "this shot is still rendering; wait until it is done")
            if is_pov(p) and not person.is_character():
                raise HTTPException(400, f"person {n} has no portrait to draw again: POV shots describe people in "
                                         "words")
            if not is_interaction(p) or person.is_character():
                raise HTTPException(400, f"person {n} has no portrait to draw again"
                                    + (f": {person.character} is drawn from their own sheet" if person.character else ""))
            person.take += 1
        run(store.update, name, apply)
        run(queue_shot, store, pipeline, worker, name, sid)
        return back(name)

    @app.post("/p/{name}/review/{sid}/upload")
    async def review_upload(name: str, sid: str, image: UploadFile = File(...)):
        need_shot(name, sid, generated_only=True)
        data = await image.read()
        try:
            cid = await run_in_threadpool(run, pipeline.add_upload, name, ("shot", sid), data)
        except PipelineError as e:  # not an image
            raise HTTPException(400, str(e))
        await run_in_threadpool(run, pipeline.approve, name, ("shot", sid), cid)
        await run_in_threadpool(recaption_if_captioning, name, sid)
        await run_in_threadpool(train_if_full, pipeline, worker, name)
        return back(name)

    @app.post("/p/{name}/review/fill")
    async def review_fill(request: Request, name: str):
        axes = kind_of(p := load(name)).axes(p)
        await run_in_threadpool(pipeline.adults_only, name)  # before the shot is added: a refusal adds nothing
        form = await request.form()
        axis, value = str(form.get("axis")), str(form.get("value"))
        if axis.startswith("cast."):  # a concept's cast trait: the value must be one the pool can draw
            ok = (p.kind == "concept" and axis[5:] in CAST_DIMS
                  and value in pool_values(p.options.subject_pool, axis[5:]))
        else:
            ok = axis in axes and value in axes[axis]
        if not ok:
            raise HTTPException(400, "invalid axis value")
        sid = await run_in_threadpool(store.update, name, lambda p: kind_of(p).fill_shot(p, axis, value, None).id)
        await run_in_threadpool(queue_shot, store, pipeline, worker, name, sid)
        return back(name)

    @app.post("/p/{name}/review/done")
    def review_done(name: str):
        load(name)
        store.update(name, lambda p: setattr(p, "stage", Stage.CAPTIONS))
        # only items without a caption: clicking again must not overwrite captions the user edited
        queue_captions(name)
        return go(f"/p/{name}/captions")
