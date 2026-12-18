"""The LoRA catalog of the character designer (design 2026-12-17): look, filter, correct, let the AI sort, test images."""
import os
from pathlib import Path
from urllib.parse import urlencode

from fastapi import Form, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import ValidationError

from ..lora_catalog import FAMILIES, SORT_KEY, TYPES, CatalogError, Correction, matches, offered
from ..lora_tests import FILE_RE
from .app import registrar

PER_PAGE = 48
PORTION = 10  # LoRAs per sorting job: renders and chat messages run in between
STATES = {"": "all", "unsorted": "not sorted yet", "untested": "no test images", "hidden": "hidden"}
_MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm"}


@registrar
def register(app, store, pipeline, worker, render, go, load):
    catalog, designer = pipeline.catalog, pipeline.designer

    def sorting() -> int:
        """How many sorting jobs run or wait."""
        return sum(j.fn == catalog.sort for j in jobs())

    def testing() -> set[str]:
        """The ids of the LoRAs whose test runs or waits."""
        return {j.args[1] for j in jobs() if j.fn == designer.test_lora}

    def jobs() -> list:
        return [j for j in (worker.current_job, *worker.jobs()) if j is not None]

    def chosen(found: list, q: str, family: str, type: str, state: str) -> list:
        """The entries the filter shows."""
        return [e for e in found if e.hidden == (state == "hidden") and (state != "unsorted" or catalog.to_sort(e))
                and (state != "untested" or catalog.to_test(e)) and (not family or (e.family or "unknown") == family)
                and (not type or e.type == type) and matches(e, q)]

    def entry(eid: str):
        try:
            e = catalog.get(eid)
        except CatalogError as e:
            raise HTTPException(409, str(e))
        if e is None:
            raise HTTPException(404, "no such LoRA")
        return e

    @app.get("/designer/loras")
    def catalog_page(request: Request, q: str = "", family: str = "", type: str = "", state: str = "", page: int = 1):
        error, found = None, []
        try:
            found = catalog.entries(fresh=True)  # the user may have just changed something in LoRA Manager
        except CatalogError as e:
            error = str(e)
        unsorted = sum(catalog.to_sort(e) for e in found)
        total = len(found)
        found = chosen(found, q, family, type, state)
        waiting, listed = testing(), designer.checkpoints()
        untested = [e for e in found if catalog.to_test(e) and e.id not in waiting]
        found.sort(key=lambda e: not e.favorite and e.project is None)  # the user's own and favourites first
        pages = max(1, -(-len(found) // PER_PAGE))
        page = min(max(page, 1), pages)
        query = {k: v for k, v in (("q", q), ("family", family), ("type", type), ("state", state)) if v}
        return render(request, "loras.html", entries=found[(page - 1) * PER_PAGE:page * PER_PAGE], found=len(found), total=total,
                      error=error, problem=catalog.problem, manager=catalog.manager, unsorted=unsorted, sorting=sorting(),
                      testing=waiting, stopped=designer.tests_stopped, untested=len(untested), images=designer.test_images(untested, listed), offered=offered,
                      filter=query,
                      families=FAMILIES, types=TYPES, states=STATES, q=q, family=family, type=type, state=state, page=page,
                      pages=pages, link=lambda n: "/designer/loras?" + urlencode(query | {"page": n}),
                      back=urlencode(query | ({"page": page} if page > 1 else {})))

    @app.post("/designer/loras/sort")
    def catalog_sort():
        if not sorting():
            try:
                ids = [e.id for e in catalog.unsorted()]
            except CatalogError as e:
                raise HTTPException(409, str(e))
            for i in range(0, len(ids), PORTION):
                part = ids[i:i + PORTION]
                worker.submit_late(f"{SORT_KEY}: sort {i + 1}-{i + len(part)} of {len(ids)}", catalog.sort, SORT_KEY, part,
                                   offline=True)
        return go("/designer/loras")

    @app.post("/designer/loras/test")
    def catalog_test(ids: list[str] = Form([]), every: str = Form(""), q: str = Form(""), family: str = Form(""),
                     type: str = Form(""), state: str = Form(""), back: str = Form("")):
        """Test images for the chosen LoRAs, or for every untested one the filter shows."""
        try:
            found = catalog.entries()
        except CatalogError as e:
            raise HTTPException(409, str(e))
        waiting = testing()
        picked = ([e for e in chosen(found, q, family, type, state) if catalog.to_test(e)] if every
                  else [e for e in found if e.id in ids and offered(e)])
        if not picked:
            raise HTTPException(409, "none of these LoRAs can be tested")
        designer.start_tests()
        # one family after the other: each change of the model costs a load. Those that failed before come last
        for e in sorted(picked, key=lambda e: (bool(e.test and e.test.error), e.family)):
            if e.id not in waiting:
                worker.submit_late(f"{SORT_KEY}: test {e.title[:60]}", designer.test_lora, SORT_KEY, e.id)
        return go(f"/designer/loras{'?' + back if back else ''}" + (f"#l-{picked[0].id}" if len(picked) == 1 else ""))

    @app.get("/lora-tests/{file}")
    def test_file(file: str):
        path = catalog.tests.dir / file
        if not FILE_RE.fullmatch(file) or not path.is_file():
            raise HTTPException(404)
        try:
            data = path.read_bytes()
        except OSError:  # deleted meanwhile
            raise HTTPException(404)
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=86400"})  # an image never changes

    @app.post("/designer/loras/test/stop")
    def catalog_test_stop():
        for j in jobs():
            if j.fn == designer.test_lora:
                worker.cancel(j.id)
        return go("/designer/loras")

    @app.post("/designer/loras/{eid}")
    def catalog_correct(eid: str, type: str = Form(""), family: str = Form(""), summary: str = Form(""),
                        trigger: str = Form(""), strength: str = Form(""), hidden: str = Form(""), back: str = Form("")):
        entry(eid)
        try:
            correction = Correction(type=type or None, family=family or None, summary=summary, trigger=trigger,
                                    strength=strength.strip().replace(",", ".") or None, hidden=bool(hidden))
        except ValidationError as e:
            err = e.errors()[0]
            raise HTTPException(400, f"{err['loc'][0]}: {err['msg']}")
        try:
            catalog.correct(eid, correction)
        except KeyError:
            raise HTTPException(409, "a LoRA trained in chargen is changed on its project's pages")
        return go(f"/designer/loras{'?' + back if back else ''}#l-{eid}")

    @app.get("/designer/loras/{eid}/preview")
    def catalog_preview(eid: str):
        # abspath, not resolve: it takes out "..", but a folder the user linked into the LoRA folder stays inside it
        path = Path(os.path.abspath(found)) if (found := catalog.preview(eid)) else None
        if (path is None or path.suffix.lower() not in _MEDIA or not path.is_file()
                or not any(path.is_relative_to(os.path.abspath(d)) for d in catalog.folders)):
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})  # its address changes with the file
