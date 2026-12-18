from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

import random

from ..concept_vocab import (GENDER_LABEL, GENDER_NOUN, GENDERED_DIMS, GENDERS, MAX_PEOPLE, MAX_POV_PEOPLE, POV_TAGS,
                             SUBJECT_DIMENSIONS, gendered_key, view_index)
from ..kinds import kind_of
from ..concept_bible import CastError, character_slot
from ..concept_prompts import is_interaction, is_pov, sheet_drawn, shots_drawn, uses_references
from ..models import CastSlot, Stage, Tag, TagCategory
from ..pipeline import AdultsOnlyError, PipelineError
from ..rating import RATINGS, generation_block, retag
from ..source_lora import refresh_readable
from .routes_dataset import train_if_full
from ..tags import split_tags
from .app import registrar


def queue_panel(store, pipeline, worker, name: str, key: str) -> None:
    n = store.load(name).options.panel_candidates
    for cid in pipeline.queue_candidates(name, ("panel", key), n):
        worker.submit(f"{name}: panel {key}", pipeline.render_panel, name, key, cid)


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def castable() -> list[str]:
        """Character projects an interaction can cast: a trigger and a finished body sheet (character_slot)."""
        out = []
        for n in store.names():
            try:
                character_slot(store.load(n))
            except (CastError, OSError, ValueError):
                continue
            out.append(n)
        return out

    @app.get("/p/{name}/bible")
    def bible_page(request: Request, name: str):
        p = load(name)
        group = p.kind == "concept" and is_interaction(p)
        # one panel per reference (the depth-panel option): from the panels, or from the bible before a save
        # rebuilds them
        has_views = group or any(view_index(pl.key) is not None for pl in p.panels)
        return render(request, "bible.html", p=p, cats=list(TagCategory), analyzing=p.stage == Stage.NEW, warn_borderline=True,
                      subject_dimensions=SUBJECT_DIMENSIONS, max_people=MAX_PEOPLE, max_pov_people=MAX_POV_PEOPLE,
                      pov_tags=POV_TAGS, gendered_dims=GENDERED_DIMS, gender_label=GENDER_LABEL,
                      characters=castable() if group else [],
                      drawn=p.kind == "concept" and sheet_drawn(p),
                      shots_drawn=p.kind == "concept" and shots_drawn(p), has_views=has_views)

    @app.post("/p/{name}/analyze")
    def analyze_retry(name: str):
        def clear(p):
            if p.stage != Stage.NEW:  # the bible exists (and may be edited): never re-analyze over it
                return False
            p.analyze_error = None  # the page polls again until the queued job finishes
            return True

        p = load(name)
        if not store.update(name, clear):
            raise HTTPException(409, "this project has already been analyzed")
        if p.source == "import":  # the tag job may never have run (cancelled on the queue page, a restart)
            worker.submit(f"{name}: read imported images", pipeline.tag_imports, name)
        worker.submit(f"{name}: analyze", pipeline.analyze, name)
        return go(f"/p/{name}/bible")

    @app.post("/p/{name}/bible")
    async def bible_save(request: Request, name: str):
        load(name)
        form = await request.form()
        action = form.get("action", "save")
        trigger = str(form.get("trigger", "")).strip().lower()
        if action == "continue" and not trigger:
            raise HTTPException(400, "set a trigger word first")
        rating = str(form.get("rating", "")).strip()  # absent: the stored one stays
        if rating and rating not in RATINGS:
            raise HTTPException(400, f"unknown rating {rating!r}")
        lines = lambda key: [x.strip() for x in str(form.get(key, "")).splitlines() if x.strip()]
        # Cast characters are loaded here, before this project's lock is taken: never two project locks at once.
        posted = {str(form.get(f"slot_character_{i}", "")).strip() for i in range(MAX_PEOPLE)} - {""}
        characters = {}
        for who in posted:
            try:
                characters[who] = await run_in_threadpool(store.load, who)
            except (OSError, ValueError) as e:  # reported below, only if a row in use names it
                characters[who] = e

        def cast_lookup(who: str):
            """The adults-only guard's cast characters: the ones loaded above (posted rows), outside the lock."""
            found = characters.get(who)
            return None if isinstance(found, Exception) else found

        def cast_slots(people: int, stored: list[CastSlot]) -> list[CastSlot]:
            """The posted Cast rows: a role, and a pool person or a character with its share. A character that
            cannot be cast any more but is still the stored one keeps its snapshot (rendering then says why)."""
            slots = []
            for i in range(people):
                role = str(form.get(f"slot_role_{i}", ""))
                who = str(form.get(f"slot_character_{i}", "")).strip()
                if not who:
                    gender = str(form.get(f"slot_gender_{i}", ""))
                    slots.append(CastSlot(role=role, gender=gender if gender in GENDER_NOUN else ""))
                    continue
                share = int(form.get(f"slot_share_{i}") or 100)
                try:
                    found = characters[who]
                    if isinstance(found, FileNotFoundError):
                        raise CastError(f"there is no project named {who!r} to cast")
                    if isinstance(found, Exception):
                        raise CastError(f"{who} cannot be loaded: {found}")
                    slots.append(character_slot(found, role=role, share=share))
                except CastError as e:
                    if who != stored[i].character:
                        raise HTTPException(400, str(e))
                    slots.append(CastSlot(**stored[i].model_dump() | {"role": role, "share": share}))
            return slots

        def apply_source(p, camera: str | None = None):
            """The old LoRA's own words, and the pov tag its prompts carry: added or removed when the camera changes
            (camera: before this save). What verdicts check follows the core tags."""
            lora = p.source_lora
            if lora is None:
                return
            if "old_trigger" in form:
                lora.trigger = " ".join(str(form["old_trigger"]).split())
            if "extra_tags" in form:
                lora.extra = split_tags(str(form["extra_tags"]))
            if camera is not None and p.bible.camera != camera:
                rest = [t for t in lora.extra if t not in POV_TAGS]
                lora.extra = ["pov", *[t for t in lora.extra if t != "pov"]] if p.bible.camera == "pov" else rest
            refresh_readable(p)

        def apply_concept(p):
            from ..kinds.concept import CONCEPT, rebuild_panels
            b, o = p.bible, p.options
            if p.source == "lora" and posted:  # the old LoRA cannot draw them, but the captions would name them
                raise HTTPException(400, "a translated LoRA cannot cast characters")
            people, setting, genders, slots = b.people, b.setting, b.genders, b.cast_slots()  # padded: an old
            # project's missing slots are blank ones, so a first save changes nothing
            camera, viewer = b.camera, b.viewer
            b.trigger = trigger
            b.description = str(form.get("description", b.description))
            b.style = str(form.get("style", b.style))
            b.setting = str(form.get("setting", "")).strip()
            b.tags = split_tags(str(form.get("concept_tags", "")))
            if b.concept_type == "action":
                new_camera = str(form.get("camera", camera))
                if new_camera not in ("scene", "pov"):
                    raise HTTPException(400, f"unknown camera {new_camera!r}")
                if new_camera != camera and sheet_drawn(p):
                    # the mannequin panels are drawn for one camera, and every shot copies them
                    raise HTTPException(409, "the concept sheet already has images: make a new project to change "
                                             "the camera")
                if new_camera != camera and shots_drawn(p):  # their captions take "pov" from the bible's camera
                    raise HTTPException(409, "shots already have images: make a new project to change the camera")
                new_people = int(form.get("people") or 1)
                if new_camera == "pov" and new_people > MAX_POV_PEOPLE:
                    raise HTTPException(400, f"a POV action shows at most {MAX_POV_PEOPLE} people on screen, besides "
                                             "the viewer")
                b.camera = "scene"  # in an order the bible's validator accepts: people first, then the camera
                b.people = new_people
                if b.people != people and sheet_drawn(p):
                    # the approved mannequins show the old number of people, and every shot copies them
                    raise HTTPException(409, "the concept sheet already shows "
                                             f"{people} {'person' if people == 1 else 'people'}: "
                                             "make a new project to change how many perform it")
                if b.people != people and shots_drawn(p):  # with the mannequins off: their casts were dealt for it
                    raise HTTPException(409, "shots already have images: make a new project to change how many "
                                             "perform it")
                b.camera = new_camera
                if b.camera == "pov":  # the camera, not the action: POV captions keep these explicit
                    b.tags = [t for t in b.tags if t not in POV_TAGS]
                if is_pov(p) and "viewer_role" in form:  # the Cast card's viewer row
                    gender = str(form.get("viewer_gender", ""))
                    b.viewer = CastSlot(role=str(form.get("viewer_role", "")),
                                        gender=gender if gender in GENDER_NOUN else "")
            if is_interaction(p) and "slot_role_0" in form:  # the Cast card (shown once the bible has 2+ people)
                b.slots = cast_slots(b.people, b.cast_slots())  # a new list: the padded cast_slots() are copies
            b.genders = form.get("genders", b.genders)
            if b.genders != genders:
                if sheet_drawn(p):  # the mannequins already drawn are of the old sex
                    raise HTTPException(409, "the concept sheet already has images: make a new project to change "
                                             "who the dataset shows")
            mannequins = b.mannequins
            if "mannequin_options" in form:  # the checkboxes post nothing when unticked; an old page has neither
                new_m, new_d = "mannequins" in form, "depth_panels" in form
                if new_d and not new_m:  # the bible's validator says so too, but as a pydantic dump
                    raise HTTPException(400, "depth-guided panels need the mannequin sheet")
                if (new_m, new_d) != (b.mannequins, b.depth_panels):
                    if sheet_drawn(p):
                        raise HTTPException(409, "the concept sheet already has images: make a new project to change "
                                                 "the mannequin options")
                    if shots_drawn(p):  # rendered from the references (sheet_drawn: not drawn)
                        raise HTTPException(409, "shots already have images: make a new project to change the "
                                                 "mannequin options")
                b.depth_panels = False  # in an order the bible's validator accepts: depth off, mannequins, depth
                b.mannequins = new_m
                b.depth_panels = new_d
                if form.get("depth_strength"):
                    b.depth_strength = float(form["depth_strength"])
            # male panels; one person -> a group: view panels; an undrawn group action made before view panels;
            # the mannequins on or off (depth panels change no keys)
            if (b.genders != genders or b.people != people or b.camera != camera or b.mannequins != mannequins
                    or not sheet_drawn(p)):
                rebuild_panels(p)
            if b.mannequins and not mannequins and p.stage not in (Stage.NEW, Stage.BIBLE, Stage.SHEET):
                # the references stopped being the approved panels: back to drawing the sheet; the planned shots
                # (none rendered: refused above) are planned again from it when it is finished
                p.stage = Stage.SHEET
                p.shots = [s for s in p.shots if s.imported]  # imported images are no plan: they stay
            o.style_mode = form.get("style_mode", "varied")
            o.alt_styles = lines("alt_styles")
            o.caption_format = form.get("caption_format", "multi")
            apply_source(p, camera)
            if not p.plans_by_topup:  # an import's top-up plans its shots: its page has no Shots field
                o.shot_count = int(form.get("shot_count") or 0)
            o.seed = int(form.get("seed") or 0)
            pool = {d: lines(f"pool_{d}") for d in SUBJECT_DIMENSIONS}
            pool["gender"] = list(GENDERS[b.genders])  # the gender option, not a free list
            if b.concept_type == "outfit":  # not on the form (the concept is the outfit): keep what is stored
                pool["outfit"] = o.subject_pool.get("outfit", [])
            for dim in GENDERED_DIMS:  # per-gender lists: a posted box (even emptied) wins, an absent one keeps
                for g in GENDER_LABEL:  # what is stored (the outfit concept has none on its page)
                    key = gendered_key(dim, g)
                    values = lines(f"pool_{key}") if f"pool_{key}" in form else o.subject_pool.get(key, [])
                    if values:
                        pool[key] = values
            # lists the page has no box for (a hand-made "body:1other": valid, never dealt by Who) are kept
            pool |= {k: v for k, v in o.subject_pool.items() if ":" in k and k.partition(":")[2] not in GENDER_LABEL}
            o.subject_pool = pool
            # Shots not rendered yet follow the new cast size and setting; rendered ones keep what they show.
            todo = [s for s in p.shots if not s.candidates]
            rng = random.Random()
            redeal = b.people != people or b.genders != genders or b.cast_slots() != slots or b.camera != camera
            if redeal and todo:  # one draw
                CONCEPT.deal(p, todo, rng.random())
            elif b.viewer != viewer and todo:  # only the viewer changed: the people on screen stay
                for s, v in zip(todo, CONCEPT.new_viewers(p, len(todo), rng.random())):
                    s.viewer = v
            if bool(b.setting) != bool(setting) and todo:  # backgrounds <-> the setting's lights; a reworded
                values = list(CONCEPT.axes(p)["background"])  # setting keeps them
                start = rng.randrange(len(values))
                dealt = [values[(start + i) % len(values)] for i in range(len(todo))]
                rng.shuffle(dealt)
                for s, bg in zip(todo, dealt):
                    s.background = bg

        def apply(p):
            if rating and rating != p.rating:  # saved Test-grid prompts follow; their cells then show as stale
                p.grid.prompts = [retag(x, p.rating, rating) for x in p.grid.prompts]
                p.rating = rating
            if p.kind == "concept":
                apply_concept(p)
                if action != "continue":
                    return False
                if p.stage in (Stage.NEW, Stage.BIBLE) and not generation_block(p, cast_lookup):
                    if uses_references(p):  # before anything is saved: a project stuck at an empty sheet otherwise
                        try:
                            pipeline.check_references(p)
                        except PipelineError as e:
                            raise HTTPException(409, str(e))
                    p.stage = Stage.SHEET
                    return True
                # the mannequins back on after the references were the sheet: nothing drawn yet, draw it now
                return (p.stage == Stage.SHEET and p.bible.mannequins and not any(x.candidates for x in p.panels)
                        and not generation_block(p, cast_lookup))
            b = p.bible
            b.trigger = trigger
            b.subject = str(form.get("subject", "1girl")).strip() or "1girl"
            b.description = str(form.get("description", b.description))
            b.outfit = str(form.get("outfit", b.outfit))
            b.style = str(form.get("style", b.style))
            b.tags = [Tag(name=t, category=c) for c in TagCategory for t in split_tags(str(form.get(f"tags_{c.value}", "")))]
            o = p.options
            o.outfit_mode = form.get("outfit_mode", "fixed")
            o.style_mode = form.get("style_mode", "locked")
            apply_source(p)
            if not p.plans_by_topup:  # an import's page has neither: top-up plans its shots, and it has no sheet
                o.shot_count = int(form.get("shot_count") or 0)
                o.include_sheet = "include_sheet" in form
            o.seed = int(form.get("seed") or 0)  # an emptied seed field means 0
            o.caption_format = form.get("caption_format", "multi")
            o.alt_outfits = lines("alt_outfits")
            o.alt_styles = lines("alt_styles")
            if action == "continue" and p.stage in (Stage.NEW, Stage.BIBLE) and not generation_block(p, cast_lookup):
                # an imported character has no sheet: its Dataset page tops it up (design 2026-12-09)
                p.stage = Stage.REVIEW if p.source == "import" else Stage.SHEET
                return True
            return False

        try:  # store.update saves nothing when apply raises, so a bad value never half-saves
            start = await run_in_threadpool(store.update, name, apply)
        except (ValueError, ValidationError) as e:
            raise HTTPException(400, f"invalid value: {e}")
        p = await run_in_threadpool(store.load, name)
        if p.source == "lora":  # no sheet: the probe comes next (design 2026-12-13)
            on = start or (action == "continue" and p.stage not in (Stage.NEW, Stage.BIBLE))
            return go(f"/p/{name}/{'probe' if on else 'bible'}")
        if uses_references(p) and (start or p.stage not in (Stage.NEW, Stage.BIBLE)):
            # no mannequins: the references are the panels, approved as they are (also when the mannequins go off
            # after the sheet step began: its page has nothing to render)
            try:
                await run_in_threadpool(pipeline.use_references, name)
            except PipelineError as e:  # e.g. a reference that became unreadable (Continue checked it before)
                raise HTTPException(409, f"the bible was saved, but {e}")
            return go(f"/p/{name}/sheet" if start else f"/p/{name}/bible")
        if start and p.source == "import" and p.kind == "character":
            await run_in_threadpool(train_if_full, pipeline, worker, name)  # imported full, "train when full" on
            return go(f"/p/{name}/dataset")
        if start:  # every panel drawn from the references alone (a character's front; an interaction's views)
            k = kind_of(p)
            try:
                for key in [x for x in k.panel_keys(p) if k.panel_source(p, x) is None]:
                    await run_in_threadpool(queue_panel, store, pipeline, worker, name, key)
            except AdultsOnlyError:  # e.g. a cast character not on this form: the sheet page's banner says why
                pass
            return go(f"/p/{name}/sheet")
        return go(f"/p/{name}/bible")
