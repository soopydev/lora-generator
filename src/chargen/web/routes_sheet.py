import threading

from fastapi import File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from ..pipeline import AdultsOnlyError, PipelineError
from ..concept_prompts import is_pov, panel_view, uses_references
from ..concept_vocab import POV_VIEW_LABEL, VIEW_LABEL, VIEWS, view_index
from ..kinds import kind_of
from .app import registrar
from .routes_bible import queue_panel

# Check-then-queue must be atomic: sync routes run in a threadpool, so a double-clicked "approve"
# could otherwise queue every other panel twice.
_start_lock = threading.Lock()


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def check(name: str, key: str | None = None):
        p = load(name)  # 404 for unknown / invalid project names
        if key is not None and key not in kind_of(p).panel_keys(p):
            raise HTTPException(404, "unknown panel")

    def refuse_render(name: str):
        """Mannequins off: each panel is its own reference, approved as it is."""
        if uses_references(load(name)):
            raise HTTPException(409, "the references are the panels: there is nothing to regenerate")

    def start_panels_after(name: str, key: str):
        """Queue the panels drawn from the one just approved (the other views after the front; a male panel after
        its female view) that have no candidates yet, or only failed ones (e.g. regenerated before its view was
        approved)."""
        with _start_lock:
            p = store.load(name)
            k = kind_of(p)
            for panel in p.panels:
                if k.panel_source(p, panel.key) == key and all(c.status == "failed" for c in panel.candidates):
                    queue_panel(store, pipeline, worker, name, panel.key)

    def after_approve(name: str, key: str):
        try:
            start_panels_after(name, key)
        except AdultsOnlyError:  # the approval stands; the banner says why nothing new is drawn
            pass
        return go(f"/p/{name}/sheet")

    @app.get("/p/{name}/sheet")
    def sheet_page(request: Request, name: str):
        p = load(name)
        if p.source == "lora":  # nothing to draw from: the probe takes the sheet's place (design 2026-12-13)
            return go(f"/p/{name}/probe")
        all_approved = all(pl.approved_path() for pl in p.panels)
        views = {pl.key: panel_view(p, pl.key) for pl in p.panels if view_index(pl.key) is not None}
        pov = p.kind == "concept" and is_pov(p)
        body = p.bible.viewer_body if pov else []
        viewer_body = {k: i < len(body) and body[i] for k in views if (i := view_index(k)) is not None} if pov else {}
        return render(request, "sheet.html", p=p, busy=p.busy(), warn_borderline=True, all_approved=all_approved, views=views,
                      view_label=POV_VIEW_LABEL if pov else VIEW_LABEL, viewer_body=viewer_body,
                      views_locked=any(s.candidates for s in p.shots if not s.imported), refs_mode=uses_references(p))

    @app.post("/p/{name}/sheet/{key}/view")
    async def sheet_view(request: Request, name: str, key: str):
        """Label an interaction panel with the view it shows: shots are planned for, and copy, these views. A POV
        panel also says whether the viewer's hands show (an unchecked box posts nothing: they do not)."""
        check(name, key)
        i = view_index(key)
        if i is None:
            raise HTTPException(404, "only interaction panels have a view label")
        form = await request.form()
        view = str(form.get("view", ""))
        if view not in VIEWS:
            raise HTTPException(400, f"unknown view {view!r}")

        def apply(p):
            if any(s.candidates for s in p.shots if not s.imported):  # their references were picked from the old labels
                raise HTTPException(409, "shots were already generated from these views: make a new project to "
                                         "relabel them")
            views = list(p.bible.views)
            views += [panel_view(p, f"view{j + 1}") for j in range(len(views), i + 1)]  # the unlabelled default
            views[i] = view
            p.bible.views = views  # assigned, so the views validator runs
            if is_pov(p):
                body = list(p.bible.viewer_body)
                body += [False] * (i + 1 - len(body))
                body[i] = "viewer_body" in form
                p.bible.viewer_body = body
            if any(not s.imported for s in p.shots):  # nothing rendered yet: plan again, so the shots follow
                k = kind_of(p)  # the views the panels show (imported images stay)
                p.shots = [s for s in p.shots if s.imported] + k.generate_shots(p) + k.sheet_shots(p)
        await run_in_threadpool(store.update, name, apply)
        return go(f"/p/{name}/sheet")

    @app.post("/p/{name}/sheet/{key}/approve/{cid}")
    def sheet_approve(name: str, key: str, cid: str):
        check(name, key)
        try:
            pipeline.approve(name, ("panel", key), cid)
        except PipelineError as e:
            raise HTTPException(400, str(e))
        return after_approve(name, key)

    @app.post("/p/{name}/sheet/{key}/regenerate")
    async def sheet_regenerate(request: Request, name: str, key: str):
        check(name, key)
        refuse_render(name)
        form = await request.form()

        def apply(p):
            panel = p.panel(key)
            panel.notes = str(form.get("notes", "")).strip()
            panel.prompt_override = str(form.get("prompt_override", "")).strip() or None
        await run_in_threadpool(store.update, name, apply)
        await run_in_threadpool(queue_panel, store, pipeline, worker, name, key)
        return go(f"/p/{name}/sheet")

    @app.post("/p/{name}/sheet/{key}/upload")
    async def sheet_upload(name: str, key: str, image: UploadFile = File(...)):
        check(name, key)
        refuse_render(name)
        data = await image.read()
        try:  # decoding/re-encoding a large image must not stall the event loop (and every poll)
            cid = await run_in_threadpool(pipeline.add_upload, name, ("panel", key), data)
        except PipelineError as e:  # not an image
            raise HTTPException(400, str(e))
        await run_in_threadpool(pipeline.approve, name, ("panel", key), cid)
        return await run_in_threadpool(after_approve, name, key)

    @app.post("/p/{name}/sheet/done")
    def sheet_done(name: str):
        check(name)
        try:
            pipeline.finish_sheet(name)
        except PipelineError as e:
            raise HTTPException(400, str(e))
        return go(f"/p/{name}/dataset" if load(name).source == "import" else f"/p/{name}/shots")
