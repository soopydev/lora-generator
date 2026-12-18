"""The character designer (design 2026-12-17): a design's traits, LoRAs, scene, images and versions, changed by hand."""
import re

from fastapi import Depends, Form, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import ValidationError

from ..design_chat import MAX_INSTRUCTION, MAX_MESSAGE
from ..designer import KEY, MAX_COUNT
from ..designs import GROUPS, MANY_LORAS, SUBJECTS, Design, lora_change, record, remove_lora, remove_trait, restore
from ..designs import differences, edits, trait_change
from ..errors import PipelineError
from ..lora_catalog import FAMILIES, MAX_STRENGTH, MIN_STRENGTH, CatalogError, entry_id, matches, offered
from ..rating import ADULT_ONLY, RATINGS
from ..tags import split_tags
from .app import registrar
from .routes_scenes import cancel_and_wait

FILE_RE = re.compile(r"[a-z0-9]+\.png")
TAKEN = {"loras"}  # /designer/loras is the catalog
HITS = 12


@registrar
def register(app, store, pipeline, worker, render, go, load):
    designer, catalog = pipeline.designer, pipeline.catalog
    designs = designer.store

    def load_design(name: str) -> Design:
        try:
            return designs.load(name)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "no such design")

    def page(request: Request, name: str, error: str | None = None):
        """The whole page; htmx takes the part it asked for (hx-select). A refusal is shown on it, as a 409."""
        d, blocks, warnings, hidden, problem = load_design(name), [], [], {}, None
        project_rating = d.rating
        try:
            known = designer.entries(d)
            blocks, warnings = designer.check(d, known).blocks, designer.warnings(d, known)
            hidden, project_rating = designer.image_blocks(d, known), designer.project_rating(d, known)
        except CatalogError as e:  # the change itself was made
            problem = str(e)
        key = f"{KEY}{d.name}"
        open_message = next((m for m in d.messages if m.open), None)
        now = worker.current_job
        ahead = now.label if open_message and now is not None and now.fn != designer.answer else None
        busy = d.busy() or any(j is not None and j.project == key for j in (now, *worker.jobs()))
        listed, words = designer.checkpoints(), designer.words()
        response = render(
            request, "design.html", d=d, error=error, problem=problem, blocks=blocks, busy=busy, eid=entry_id,
            open_message=open_message, ahead=ahead, ai_problems=pipeline.llm.problems(),
            max_message=MAX_MESSAGE, max_instruction=MAX_INSTRUCTION, project_rating=project_rating,
            project_there=bool(d.project) and (store.dir(d.project) / "project.json").is_file(),
            seen={i.id: differences(d, i, words) for i in d.images}, edits={i.id: edits(d, i) for i in d.images if i.parent},
            warnings=warnings, image_blocks=hidden, groups=GROUPS, subjects=SUBJECTS, ratings=RATINGS, families=FAMILIES,
            counts={f: len(d.enabled(f)) for f in FAMILIES}, many=MANY_LORAS, strengths=(MIN_STRENGTH, MAX_STRENGTH),
            max_count=MAX_COUNT, listed=listed,
            chosen={f: designer.checkpoint(d, f, listed[f]) for f in FAMILIES}, look=d.image(d.look),
            images=list(reversed(d.images)), adult=d.rating in ADULT_ONLY, adult_ratings=ADULT_ONLY, crumb=(d.name, f"/designer/{d.name}"))
        response.status_code = 409 if error else 200
        return response

    def done(request: Request, name: str, act):
        """Do it, then the page again: for htmx at once, else by a redirect."""
        name = load_design(name).name  # the stored spelling
        try:
            act(name)
        except FileNotFoundError:  # deleted meanwhile
            raise HTTPException(404, "no such design")
        except (PipelineError, CatalogError) as e:  # AdultsOnlyError too: shown on the page
            return page(request, name, str(e))
        return page(request, name) if request.headers.get("HX-Request") == "true" else go(f"/designer/{name}")

    def read_again(name: str, iid: str) -> None:
        img = designs.load(name).image(iid)
        if img is None or not img.unread:
            raise PipelineError("there is nothing to read (any more)")
        key = f"{KEY}{name}"
        if not any(j.project == key and j.fn == designer.read and j.args[1] == iid for j in worker.jobs()):
            worker.submit(f"{key}: read image {iid}", designer.read, key, iid)

    def submit(name: str, ids: list[str]) -> None:
        for iid in ids:
            worker.submit(f"{KEY}{name}: image {iid}", designer.render, f"{KEY}{name}", iid)

    @app.get("/designer")
    def designs_page(request: Request):
        cards = []
        for n in designs.names():
            try:
                d = designs.load(n)
            except (OSError, ValueError):
                cards.append({"name": n, "broken": True})
                continue
            img = d.image(d.look) or next((i for i in reversed(d.images) if i.path), None)
            cards.append({"name": n, "broken": False, "image": img.path if img else None, "rating": d.rating,
                          "nsfw": d.rating in ADULT_ONLY or bool(img and (img.adult or img.rating in ADULT_ONLY)),
                          "traits": len(d.traits), "loras": len(d.loras)})
        return render(request, "designer.html", designs=cards, ratings=RATINGS)

    @app.post("/designer")
    def design_create(name: str = Form(...), rating: str = Form("safe")):
        name = name.strip()
        try:
            path = designs.file(name)
            d = Design(name=name, rating=rating)
        except ValidationError:
            raise HTTPException(400, f"no rating {rating}")
        except ValueError as e:
            raise HTTPException(400, str(e))
        with designs.lock(name):
            if name.casefold() in TAKEN or path.exists() or any(n.casefold() == name.casefold() for n in designs.names()):
                raise HTTPException(409, f"the name {name} is taken")
            record(d, "new design")
            designs.save(d)
        return go(f"/designer/{name}")

    @app.get("/designer/{name}")
    def design_page(request: Request, name: str):
        return page(request, name)

    async def sent(request: Request) -> dict:
        return dict(await request.form())  # FastAPI takes an emptied field for a missing one

    @app.post("/designer/{name}/settings")
    def design_settings(request: Request, name: str, form: dict = Depends(sent)):
        """One field at a time: the page may not show yet what the chat did to the others."""
        new = {k: " ".join(str(form[k]).split()) for k in ("rating", "subject", "scene", "description") if k in form}
        if new.get("rating", "safe") not in RATINGS or new.get("subject", "1girl") not in SUBJECTS:
            raise HTTPException(400, "unknown rating or subject")

        def act(name: str) -> None:
            def run(d: Design) -> None:
                for k, v in new.items():
                    setattr(d, k, v)
                record(d, "changed the description, subject or scene")
            designs.update(name, run)
        return done(request, name, act)

    @app.post("/designer/{name}/traits")
    def trait_add(request: Request, name: str, group: str = Form(...), tag: str = Form("")):
        if group not in GROUPS:
            raise HTTPException(400, f"no group {group}")
        tags = split_tags(tag)
        return done(request, name, lambda name: tags and designer.change(
            name, f"added {', '.join(tags)}"[:120], lambda d: [trait_change(d, group, t, "user") for t in tags]))

    @app.post("/designer/{name}/traits/{action}")
    def trait_edit(request: Request, name: str, action: str, tag: str = Form(...)):
        def lock(by: str):
            return lambda d: [trait_change(d, t.group, t.tag, by, old=t.tag) for t in [d.trait(tag)] if t]
        make = {"remove": (f"removed {tag}", lambda d: [remove_trait(d, tag)]), "lock": (f"locked {tag}", lock("user")),
                "unlock": (f"unlocked {tag}", lock("chat"))}.get(action)
        if make is None:
            raise HTTPException(404)
        return done(request, name, lambda name: designer.change(name, *make))

    @app.get("/designer/{name}/hits")
    def lora_hits(request: Request, name: str, q: str = "", family: str = ""):
        d, error, found = load_design(name), None, []
        if q.strip():
            try:
                found = catalog.search([q], family=family, limit=HITS)
                found += [e for e in catalog.entries() if offered(e) and (not family or e.family == family)
                          and matches(e, q) and all(e.id != x.id for x in found)]  # the beginnings of words
                error = None if found else catalog.unknown
            except CatalogError as e:
                error = str(e)
        return render(request, "_lora_hits.html", d=d, q=q.strip(), hits=found[:HITS], error=error, families=FAMILIES)

    @app.post("/designer/{name}/loras")
    def lora_add(request: Request, name: str, id: str = Form(...)):
        return done(request, name, lambda name: designer.change(name, "added a LoRA", lambda d: [designer.lora_of(id)]))

    @app.post("/designer/{name}/loras/{action}")
    def lora_edit(request: Request, name: str, action: str, file: str = Form(...), strength: str = Form(""),
                  trigger: str = Form(""), on: str = Form("")):
        if action == "remove":
            make = "removed a LoRA", lambda d: [remove_lora(d, file)]
        elif action == "edit":
            fields = {"strength": strength.replace(",", "."), "trigger": " ".join(trigger.split()), "on": bool(on),
                      "by": "user"}
            make = "changed a LoRA", lambda d: [lora_change(d, file, **fields)]
        else:
            raise HTTPException(404)
        return done(request, name, lambda name: designer.change(name, *make))

    @app.post("/designer/{name}/render")
    async def design_render(request: Request, name: str):
        from fastapi.concurrency import run_in_threadpool
        form = await request.form()
        try:
            count, seed = int(form.get("count") or 1), str(form.get("seed") or "").strip()
            seed = int(seed) if seed else None
            if seed is not None and not 0 <= seed < 2**53:
                raise ValueError
        except ValueError:
            raise HTTPException(400, "images and seed are whole numbers")
        models = {f: str(form.get(f"checkpoint_{f}") or "") for f in FAMILIES if form.get(f"use_{f}")}
        return await run_in_threadpool(done, request, name,
                                       lambda name: submit(name, designer.queue_render(name, models, count, seed)))

    def whole(text: str, what: str) -> int:
        try:
            return int(text.strip() or 1)
        except ValueError:
            raise HTTPException(400, f"{what} is a whole number")

    @app.post("/designer/{name}/edit")
    def design_edit(request: Request, name: str, instruction: str = Form(""), count: str = Form(""), of: str = Form("")):
        n = whole(count, "images")
        return done(request, name, lambda name: submit(name, designer.queue_edit(name, instruction, n, of=of)))

    async def taken(request: Request) -> tuple[list[str], list[str]]:
        form = await request.form()
        return [str(t) for t in form.getlist("add")], [str(t) for t in form.getlist("remove")]

    @app.post("/designer/{name}/images/{iid}/traits")
    def image_traits(request: Request, name: str, iid: str, tags: tuple = Depends(taken)):
        return done(request, name, lambda name: designer.take_over(name, iid, *tags))

    @app.post("/designer/{name}/project")
    def design_project(request: Request, name: str, project: str = Form("")):
        name = load_design(name).name
        try:
            made = designer.make_project(name, project)
        except FileNotFoundError:
            raise HTTPException(404, "no such design")
        except (PipelineError, CatalogError) as e:
            return page(request, name, str(e))
        to = f"/p/{made}/bible"
        return Response(headers={"HX-Redirect": to}) if request.headers.get("HX-Request") == "true" else go(to)

    @app.post("/designer/{name}/images/{iid}/{action}")
    def design_image(request: Request, name: str, iid: str, action: str):
        acts = {"read": lambda name: read_again(name, iid), "pin": lambda name: designer.pin(name, iid), "unpin": lambda name: designer.pin(name, None),
                "delete": lambda name: designer.delete_image(name, iid),
                "retry": lambda name: designer.retry(name, iid) and submit(name, [iid])}
        if action not in acts:
            raise HTTPException(404)
        return done(request, name, acts[action])

    def ask(name: str, mid: str) -> None:
        worker.submit_next(f"{KEY}{name}: answer", designer.answer, f"{KEY}{name}", mid, offline=True)

    def cancel_message(name: str, mid: str) -> None:
        for job in (*worker.jobs(), worker.current_job):
            if job is not None and job.fn == designer.answer and job.args == (f"{KEY}{name}", mid):
                worker.cancel(job.id)
                return
        designer.close_message(name, mid, "cancelled")  # no job will ever answer it

    @app.post("/designer/{name}/chat")
    def chat_send(request: Request, name: str, text: str = Form(""), image: str = Form(""),
                  only_suggest: str = Form("")):
        return done(request, name, lambda name: ask(name, designer.queue_message(name, text, image or None, bool(only_suggest))))

    @app.post("/designer/{name}/chat/{mid}/{action}")
    def chat_action(request: Request, name: str, mid: str, action: str, change: str = Form("")):
        acts = {"cancel": lambda name: cancel_message(name, mid), "undo": lambda name: designer.undo_message(name, mid, change),
                "agree": lambda name: designer.agree(name, mid, change),
                "retry": lambda name: designer.retry_message(name, mid) and ask(name, mid)}
        if action not in acts:
            raise HTTPException(404)
        return done(request, name, acts[action])

    @app.post("/designer/{name}/restore")
    def design_restore(request: Request, name: str, n: int = Form(...)):
        def act(name: str) -> None:
            try:
                designs.update(name, lambda d: restore(d, n))
            except ValueError as e:
                raise PipelineError(str(e))
        return done(request, name, act)

    @app.post("/designer/{name}/delete")
    def design_delete(name: str, confirm: str = Form("")):
        """Also for a file that cannot be read: it cannot be opened, so this is the only way to remove it."""
        try:
            if not designs.file(name).exists():
                raise HTTPException(404, "no such design")
        except ValueError:
            raise HTTPException(404, "no such design")
        try:
            name = designs.load(name).name
        except (OSError, ValueError):
            pass
        if confirm.strip() != name:
            raise HTTPException(400, "type the design's name to delete it")
        cancel_and_wait(worker, f"{KEY}{name}", "design")
        designs.delete(name)
        return go("/designer")

    @app.get("/design-files/{name}/{file}")
    def design_file(name: str, file: str):
        try:
            path = designs.image_dir(name) / file
        except ValueError:
            raise HTTPException(404)
        if not FILE_RE.fullmatch(file) or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})  # an image never changes
