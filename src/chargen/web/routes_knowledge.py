"""The Knowledge page (design 2026-12-13): what the AI should know about a concept, for all projects."""
from pathlib import Path

from fastapi import File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import ValidationError

from ..knowledge import MAX_IMAGES, KnowledgeError
from ..store import IMAGE_SUFFIXES
from .app import registrar


@registrar
def register(app, store, pipeline, worker, render, go, load):
    know = pipeline.knowledge

    def project_image(project: str, rel: str) -> Path | None:
        """An image of a project that an entry may copy; None for anything else."""
        try:
            path = store.path(project, rel) if project and rel else None
        except ValueError:
            return None
        return path if path and path.suffix.lower() in IMAGE_SUFFIXES and path.is_file() else None

    def entry_or_none(eid: str):
        try:
            return know.get(eid) if eid else None
        except KnowledgeError:
            return None

    def form_page(request: Request, form: dict, entry=None, error: str | None = None, status: int = 200):
        picture = form.get("picture") if project_image(form.get("project", ""), form.get("picture", "")) else ""
        r = render(request, "knowledge_entry.html", form=form | {"picture": picture}, entry=entry, error=error,
                   max_images=MAX_IMAGES, crumb=("Knowledge", "/knowledge"))
        r.status_code = status
        return r

    @app.get("/knowledge")
    def knowledge_page(request: Request):
        try:
            return render(request, "knowledge.html", entries=know.entries(), error=None)
        except KnowledgeError as e:
            return render(request, "knowledge.html", entries=[], error=str(e))

    @app.get("/knowledge/new")
    def knowledge_new(request: Request, project: str = "", tags: str = "", look: str = "", unlike: str = "",
                      image: str = ""):
        """An empty form, or a draft: from a correction, or a translated LoRA's probe."""
        return form_page(request, {"project": project, "tags": tags, "look": look, "unlike": unlike, "picture": image})

    @app.get("/knowledge/files/{name}")
    def knowledge_file(name: str):
        path = know.image(name)
        if path is None or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/knowledge/{eid}")
    def knowledge_edit(request: Request, eid: str):
        e = know.get(eid)
        if e is None:
            raise HTTPException(404, "no such entry")
        return form_page(request, {"tags": ", ".join(e.tags), "look": e.look, "unlike": e.unlike}, e)

    @app.post("/knowledge")
    async def knowledge_save(request: Request, tags: str = Form(""), look: str = Form(""), unlike: str = Form(""),
                             id: str = Form(""), project: str = Form(""), picture: str = Form(""),
                             drop: list[str] = Form([]), image: list[UploadFile] = File([])):
        uploads = [await f.read() for f in image if f.filename]

        def save():
            add = list(uploads)
            if picture:
                if (path := project_image(project, picture)) is None:
                    raise ValueError("the project's image is gone")
                add.append(path.read_bytes())
            know.save(tags, look, unlike, id or None, add, drop)
        try:
            await run_in_threadpool(save)
        except KeyError:
            raise HTTPException(404, "this entry was deleted meanwhile")
        except (ValueError, OSError) as e:
            text = e.errors()[0]["msg"].removeprefix("Value error, ") if isinstance(e, ValidationError) else str(e)
            form = {"tags": tags, "look": look, "unlike": unlike, "project": project, "picture": picture}
            return await run_in_threadpool(form_page, request, form, entry_or_none(id), text, 400)
        return go("/knowledge")

    @app.post("/knowledge/{eid}/delete")
    def knowledge_delete(eid: str):
        know.delete(eid)
        return go("/knowledge")
