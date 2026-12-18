"""The LoRA translator's own pages (design 2026-12-13): pick an old LoRA, and the probe, which takes the sheet's place."""
import math

from fastapi import Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from ..comfy import ComfyError
from ..kinds.translated import probe_prompt
from ..models import Stage
from ..pipeline import AdultsOnlyError, PipelineError
from ..rating import RATINGS
from ..source_lora import added_tags, core_tags, default_checkpoints, draws_nothing_new, shared_tags
from .app import registrar
from .routes_dataset import train_if_full

STRENGTHS = [0.6, 0.8, 1.0]


def _number(text) -> float:
    value = float(text)  # ValueError: the caller's 400
    if not math.isfinite(value):
        raise ValueError("not a number")
    return value


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def translated(name: str):
        p = load(name)
        if p.source_lora is None:
            raise HTTPException(404, "this project was not made from a LoRA")
        return p

    @app.get("/translate")
    def translate_page(request: Request):
        try:
            loras, error = pipeline.lora_library(), None
        except ComfyError as e:
            loras, error = [], str(e)
        return render(request, "translate.html", loras=loras, error=error)

    @app.post("/translate")
    def translate_create(name: str = Form(""), kind: str = Form("character"), rating: str = Form("safe"),
                         file: str = Form("")):
        if rating not in RATINGS:
            raise HTTPException(400, f"unknown rating {rating!r}")
        try:
            pipeline.create_translation(name, kind, file, rating)
        except ComfyError as e:
            raise HTTPException(503, f"ComfyUI does not answer: {e}")
        except FileExistsError:
            raise HTTPException(409, "a project with that name already exists")
        except (PipelineError, ValueError) as e:
            raise HTTPException(400, str(e))
        return go(f"/p/{name}/bible")  # filled from the file's training tags already: nothing to analyze

    @app.get("/p/{name}/probe")
    def probe_page(request: Request, name: str):
        return page(request, name)

    def page(request: Request, name: str, refused: str | None = None, status: int = 200):
        p = translated(name)
        lora = p.source_lora
        try:
            checkpoints, offline = pipeline.source_checkpoints(), None
        except ComfyError as e:
            checkpoints, offline = [], str(e)
        strengths = sorted({c.strength for c in lora.probe})
        last = lora.probe[0] if lora.probe else None
        done = [c for c in lora.probe if c.status == "done" and c.strength > 0]
        done_checkpoints = list(dict.fromkeys(c.checkpoint for c in done))
        shown = {s: [c for c in done_checkpoints if any((x.checkpoint, x.strength) == (c, s) for x in done)]
                 for s in sorted({c.strength for c in done})}
        # the stored choice while the probe still shows it, else the strength most checkpoints have an image at
        strength = lora.strength if lora.strength in shown else max(shown, key=lambda s: len(shown[s]), default=None)
        full = max((len(x) for x in shown.values()), default=0)
        if not lora.checkpoints and strength is not None and len(shown[strength]) < full:
            strength = next(s for s in shown if len(shown[s]) == full)
        ticked = [c for c in shown.get(strength, []) if c in lora.checkpoints] or shown.get(strength, [])
        fresh = probe_prompt(p)  # follows the bible, unless the user wrote their own
        edited = last is not None and last.text != lora.probe_default
        core = core_tags(p)
        best = next((c for c in done if c.strength == strength and c.checkpoint in ticked), None)
        draft = {"project": name, "tags": ", ".join(core), "look": p.bible.description if p.kind == "concept" else "",
                 "image": best.path if best else ""} if core else None
        response = render(request, "probe.html", draft=draft, p=p, offline=offline, refused=refused, checkpoints=checkpoints,
                          cells={(c.checkpoint, c.strength): c for c in lora.probe}, strengths=strengths,
                          rows=list(dict.fromkeys(c.checkpoint for c in lora.probe)),
                          chosen=({c.checkpoint for c in lora.probe} or set(default_checkpoints(checkpoints))),
                          asked=[s for s in strengths if s] or STRENGTHS, prompt=last.text if edited else fresh,
                          changed=fresh if last is not None and fresh != lora.probe_default else None, edited=edited,
                          seed=last.seed if last else p.options.seed, core=core, added=added_tags(p), shared=shared_tags(p),
                          shown=shown, strength=strength, ticked=ticked, done_checkpoints=done_checkpoints,
                          problem=pipeline.source_problem(p), nothing_new=draws_nothing_new(p),
                          busy=any(c.status == "queued" for c in lora.probe),
                          warn_borderline=True, ready=p.stage not in (Stage.NEW, Stage.BIBLE))
        response.status_code = status
        return response

    @app.post("/p/{name}/probe")
    async def probe_render(request: Request, name: str):
        refuse = lambda why, status: run_in_threadpool(page, request, name, why, status)
        if translated(name).stage in (Stage.NEW, Stage.BIBLE):
            return await refuse("Finish the bible first.", 409)
        form = await request.form()
        text = str(form.get("strengths", ""))
        # "0,6; 0,8": with semicolons between them, a comma is a decimal point
        parts = [x.replace(",", ".") for x in text.split(";")] if ";" in text else text.split(",")
        try:
            strengths = [_number(x) for x in parts if x.strip()]
            seed = int(form.get("seed") or 0)
        except ValueError:
            return await refuse("Strengths are numbers such as 0.6, 0.8, 1.0, and the seed is a whole number.", 400)
        try:
            ids = await run_in_threadpool(pipeline.queue_probe, name, [str(x) for x in form.getlist("checkpoint")],
                                          strengths, str(form.get("prompt", "")), seed)
        except AdultsOnlyError as e:
            return await refuse(str(e), 409)
        except ComfyError as e:
            return await refuse(f"ComfyUI does not answer: {e}", 503)
        except PipelineError as e:
            return await refuse(f"Not rendered: {e}.", 400)
        for cid in ids:
            worker.submit(f"{name}: probe", pipeline.render_probe_cell, name, cid)
        return go(f"/p/{name}/probe")

    @app.post("/p/{name}/probe/done")
    async def probe_done(request: Request, name: str):
        translated(name)
        form = await request.form()
        try:
            await run_in_threadpool(pipeline.finish_probe, name, _number(form.get("strength", "")),
                                    [str(x) for x in form.getlist("checkpoint")], [str(x) for x in form.getlist("tag")])
        except ValueError:
            return await run_in_threadpool(page, request, name, "Not saved: choose a strength.", 400)
        except PipelineError as e:
            return await run_in_threadpool(page, request, name, f"Not saved: {e}.", 400)
        await run_in_threadpool(train_if_full, pipeline, worker, name)
        return go(f"/p/{name}/dataset")
