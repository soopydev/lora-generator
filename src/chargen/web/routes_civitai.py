"""The Civitai page: the upload form's fields to copy, showcase images, and the files to upload (design 2026-12-14)."""
from fastapi import Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from markupsafe import Markup
from pydantic import ValidationError

from .. import civitai
from ..captions import has_trigger
from ..models import CivitaiFields
from ..pipeline import PipelineError
from ..settings import civitai_key
from .app import registrar

ACTIONS = {"save", "prepare", "reset"}


def _list(text, whole: str = "") -> list[str]:
    """Comma-separated entries, once each. whole: an entry kept together although it has a comma itself."""
    text, first = str(text), []
    if "," in whole and whole in text:
        text, first = text.replace(whole, "", 1), [whole]
    return list(dict.fromkeys([*first, *(t for part in text.split(",") if (t := " ".join(part.split())))]))


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def page(request: Request, name: str, error: str | None = None):
        p = load(name)
        refused = pipeline.civitai_block(name, p)
        # "refused", not "blocked": base.html sets a variable of that name, which would win in the page
        ctx = {"p": p, "error": error, "refused": refused, "fields": None, "host": "civitai.com"}
        if p.lora is not None and p.lora.backend in civitai.BASE_MODELS:
            f = pipeline.civitai_fields(name, p)
            files = civitai.prepared_files(store.dir(name)) if p.civitai.prepared and not refused else []
            u = p.civitai.upload
            lora = next((n for n in files if n.endswith(".safetensors")), None)
            ctx |= {"host": civitai.upload_host(p, f), "u": u, "draft_url": civitai.draft_url(u),
                    "progress": pipeline.civitai_progress.get(name), "has_key": civitai_key(store.root) is not None,
                    "lora_mb": (store.dir(name) / civitai.DIR / lora).stat().st_size / 2**20 if lora else 0,
                    "other_draft": u.model_id is not None and u.lora != civitai.lora_id(p)}
            ctx |= {"fields": f, "saved": p.civitai.fields is not None, "base": civitai.base_model(p.lora.backend),
                    "images": civitai.showcase(p), "chosen": set(civitai.chosen_images(p)), "files": files,
                    "stale": bool(files) and p.civitai.prepared != civitai.fingerprint(p, f),
                    "preview": Markup(civitai.description_html(f.description)),  # escapes the text itself
                    "notes_preview": Markup(civitai.description_html(f.notes)),
                    "wrong_trigger": not any(has_trigger(t, p.lora.trigger) for t in f.trigger_words),
                    "other_lora": p.civitai.fields is not None and p.civitai.saved_for != civitai.lora_id(p),
                    "adult": civitai.adult_rating(p) if not f.mature else None,
                    "wrong_strength": f.strength != p.lora.strength}
        return render(request, "civitai.html", **ctx)

    @app.get("/p/{name}/civitai")
    def civitai_page(request: Request, name: str):
        return page(request, name)

    @app.post("/p/{name}/civitai")
    async def civitai_save(request: Request, name: str):
        p = load(name)
        form = await request.form()
        action = str(form.get("action", "save"))
        if action not in ACTIONS:
            raise HTTPException(400, f"unknown action {action!r}")
        if p.lora is None:
            raise HTTPException(409, "no epoch chosen on the Test page")
        if action == "reset":
            fields = images = None
        else:
            text = lambda n: str(form.get(n, "")).replace("\r\n", "\n").strip()
            number = lambda n: text(n) or None  # an empty field stays empty on Civitai
            try:  # validate before touching the project
                fields = CivitaiFields(
                    name=" ".join(str(form.get("name", "")).split()), version=" ".join(str(form.get("version", "")).split()),
                    tags=list(dict.fromkeys(t.lower() for t in _list(form.get("tags", "")))),
                    trigger_words=_list(form.get("trigger_words", ""), p.lora.trigger),
                    description=text("description"), notes=text("notes"), epochs=number("epochs"), steps=number("steps"),
                    min_strength=number("min_strength"), max_strength=number("max_strength"),
                    strength=form.get("strength", ""), mature=bool(form.get("mature")))
            except ValidationError as e:
                problem = e.errors()[0]
                raise HTTPException(400, f"invalid {' '.join(map(str, problem['loc'])) or 'strength'}: {problem['msg']}")
            images = [str(i) for i in form.getlist("image")]
            if unknown := set(images) - {c.id for c in civitai.showcase(p)}:
                raise HTTPException(400, f"not an image of the chosen epoch: {', '.join(sorted(unknown))} (reload the page)")

            if fields == await run_in_threadpool(pipeline.civitai_suggestion, name, p):
                fields = None  # nothing was typed: keep following the project
            if images == civitai.default_images(p):
                images = None

        def apply(q):
            q.civitai.fields, q.civitai.images, q.civitai.saved_for = fields, images, civitai.lora_id(p)
        await run_in_threadpool(store.update, name, apply)
        if action == "prepare":
            try:
                await run_in_threadpool(pipeline.prepare_civitai, name)
            except PipelineError as e:
                return await run_in_threadpool(page, request, name, str(e))
        return go(f"/p/{name}/civitai")

    @app.post("/p/{name}/civitai/upload")
    def civitai_upload(request: Request, name: str, mode: str = Form("continue"), looked: bool = Form(False)):
        load(name)
        try:
            pipeline.queue_civitai(name, mode, looked)
        except PipelineError as e:
            return page(request, name, str(e))
        app.state.uploads.submit(f"{name}: draft on Civitai", pipeline.upload_civitai, name)
        return go(f"/p/{name}/civitai#upload")

    @app.post("/p/{name}/civitai/upload/cancel")
    def civitai_cancel(name: str):
        load(name)
        uploads = app.state.uploads
        mine = [job for job in [*uploads.jobs(), uploads.current_job]
                if job is not None and job.project == name and job.fn == pipeline.upload_civitai]
        for job in mine:
            uploads.cancel(job.id)
        if not mine:  # its end could not be written: it must not stay "running"
            pipeline.cancel_upload(name)
        return go(f"/p/{name}/civitai#upload")
