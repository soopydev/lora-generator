"""The Corrections page (plan 2026-12-14): name a tagger mistake, let the AI check it per image, accept it."""
from collections import Counter
from urllib.parse import urlencode

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from ..corrections import core_names
from ..models import TagChange
from ..pipeline import PipelineError, answered_image, shown_candidate
from .app import registrar
from .routes_dataset import train_if_full

OPS = {"add": "missing", "remove": "wrong", "rename": "wrong name"}


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def page(request: Request, name: str, sid: str = "", error: str | None = None, form: dict | None = None,
             saved: str = "", learn: dict | None = None):
        p = load(name)
        shot = next((s for s in p.shots if s.id == sid), None)
        if sid and shot is None:
            raise HTTPException(404, "no such shot")
        cand = shown_candidate(shot) if shot else None
        rows = []
        for c in reversed(p.corrections):
            found = [(a, x) for a in c.items if (x := answered_image(p, a))]
            rows.append({"c": c, "yes": [r for r in found if c.proposed(r[0])],
                         "no": [r for r in found if not c.proposed(r[0])],
                         "done": sum(1 for a in c.items if a.done), "changed": len(c.items) - len(found)})
        known = Counter(t for s in p.shots if (c := shown_candidate(s)) for t in c.tags or s.tagger_tags)
        return render(request, "corrections.html", p=p, shot=shot, cand=cand, rows=rows, ops=OPS, error=error,
                      form={"op": "add", "scope": "image" if shot else "all"} | (form or {}), saved=saved, learn=learn,
                      core=core_names(p), sentences=any(s.nl_caption for s in p.shots),
                      fixed=[(i, c) for i, c in enumerate(shot.candidates, start=1) if c.fixes] if shot else [],
                      tags=[t for t, _ in known.most_common(400)], busy=any(c.queued for c in p.corrections),
                      read=(cand.tags or (shot.tagger_tags if cand.id == shot.approved else [])) if cand else [])

    def parse(form) -> TagChange:
        op = str(form.get("op", ""))
        if op not in OPS:
            raise HTTPException(400, f"choose one of: {', '.join(OPS.values())}")
        try:
            return TagChange(op=op, tag=str(form.get("tag", "")), to=str(form.get("to", "")))
        except ValidationError as e:
            raise HTTPException(400, e.errors()[0]["msg"].removeprefix("Value error, "))

    def run(fn, *args):
        """404 for a shot or correction that is gone, 409 for what cannot be done now."""
        try:
            return fn(*args)
        except KeyError as e:
            raise HTTPException(404, e.args[0] if e.args else "gone")
        except PipelineError as e:
            raise HTTPException(409, str(e))

    def ask(name: str, cid: str) -> None:
        worker.submit(f"{name}: check a correction", pipeline.ask_correction, name, cid)

    @app.get("/p/{name}/corrections")
    def corrections_page(request: Request, name: str, shot: str = "", saved: str = "", tag: str = "", look: str = "",
                         image: str = ""):
        learn = {"project": name, "tags": tag, "look": look, "image": image} if tag else None
        return page(request, name, shot, saved=saved, learn=learn)

    @app.post("/p/{name}/corrections")
    async def corrections_start(request: Request, name: str):
        load(name)
        form = dict(await request.form())
        one = form.get("scope") == "image"
        sid = str(form.get("shot", ""))

        def start() -> None:
            change = parse(form)
            if one and not sid:
                raise PipelineError("open this page from an image to correct only that one")
            if form.get("action") == "apply":
                if not one:
                    raise PipelineError("without asking, only one image can be changed: use a rule for all of them")
                pipeline.fix_image(name, sid, change)
                train_if_full(pipeline, worker, name)
            else:
                ask(name, pipeline.start_correction(name, change, str(form.get("look", "")), sid if one else None))
        try:
            await run_in_threadpool(start)
        except KeyError:
            raise HTTPException(404, "no such shot")
        except (PipelineError, HTTPException) as e:  # the form again, with what was typed
            text = e.detail if isinstance(e, HTTPException) else str(e)
            response = await run_in_threadpool(page, request, name, sid, text, form)
            response.status_code = 400
            return response
        return go(f"/p/{name}/corrections" + (f"?shot={sid}" if sid else ""))

    @app.post("/p/{name}/corrections/undo")
    async def corrections_undo(request: Request, name: str):
        load(name)
        form = await request.form()
        sid = str(form.get("shot", ""))
        await run_in_threadpool(run, pipeline.undo_fix, name, sid, parse(form), str(form.get("cand", "")) or None)
        await run_in_threadpool(train_if_full, pipeline, worker, name)
        return go(f"/p/{name}/corrections?shot={sid}")

    @app.post("/p/{name}/corrections/{cid}/ask")
    def corrections_ask(name: str, cid: str):
        load(name)
        run(pipeline.requeue_correction, name, cid)
        ask(name, cid)
        return go(f"/p/{name}/corrections")

    @app.post("/p/{name}/corrections/{cid}/apply")
    async def corrections_apply(request: Request, name: str, cid: str):
        p = load(name)
        form = await request.form()
        rule = form.get("action") == "rule"
        items = [tuple(str(x).split(":", 1)) for x in form.getlist("item") if ":" in str(x)]
        c = await run_in_threadpool(run, p.correction, cid)
        n = await run_in_threadpool(run, pipeline.apply_correction, name, cid, items, rule, bool(form.get("core")))
        await run_in_threadpool(train_if_full, pipeline, worker, name)
        what = {"saved": f"{c.change.label()}: " + ("now a rule for every image" if rule else
                                                    f"applied to {n} image{'s' if n != 1 else ''}")}
        if c.change.op != "remove":  # something the AI has just recognised: worth explaining for next time
            seen = next((a for a in c.items if c.proposed(a) and (rule or (a.shot, a.candidate) in items)), None)
            cand = next((x for s in p.shots if seen and s.id == seen.shot for x in s.candidates
                         if x.id == seen.candidate), None)
            what |= {"tag": c.change.to or c.change.tag, "look": c.look, "image": cand.path if cand else ""}
        return go(f"/p/{name}/corrections?{urlencode(what)}")

    @app.post("/p/{name}/corrections/{cid}/dismiss")
    def corrections_dismiss(name: str, cid: str):
        load(name)
        store.update(name, lambda p: setattr(p, "corrections", [c for c in p.corrections if c.id != cid]))
        return go(f"/p/{name}/corrections")

    @app.post("/p/{name}/rules")
    async def rules_add(request: Request, name: str):
        load(name)
        form = await request.form()
        try:
            await run_in_threadpool(pipeline.add_rule, name, parse(form), bool(form.get("core")))
        except (PipelineError, HTTPException) as e:
            response = await run_in_threadpool(page, request, name, "", e.detail if isinstance(e, HTTPException) else str(e))
            response.status_code = 400
            return response
        await run_in_threadpool(train_if_full, pipeline, worker, name)
        return go(f"/p/{name}/corrections#rules")

    @app.post("/p/{name}/rules/delete")
    async def rules_delete(request: Request, name: str):
        load(name)
        form = await request.form()
        await run_in_threadpool(run, pipeline.delete_rule, name, parse(form), bool(form.get("core")))
        await run_in_threadpool(train_if_full, pipeline, worker, name)
        return go(f"/p/{name}/corrections#rules")
