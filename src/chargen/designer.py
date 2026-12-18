"""The character designer's work on a design (design 2026-12-17): what may be drawn, and drawing it. Pipeline.designer."""
from __future__ import annotations

import logging
import random
import re
import time
from itertools import zip_longest
from typing import TYPE_CHECKING, NamedTuple

from pydantic import ValidationError

from . import backends, design_chat
from .basalt import BasaltError, BasaltStopped
from .bible import default_trigger
from .designs import (GROUPS, MANY_LORAS, Change, ChangeError, Design, DesignImage, DesignLora, DesignStore, Message, apply,
                      build_prompt, design_bible, differences, highest, make_change, new_id, record, remove_trait, trait_change, undo)
from .comfy import JobFailed
from .errors import AdultsOnlyError, PipelineError
from .llm_prompts import CHAT_SEARCH, chat_schema, chat_system, search_schema
from .lora_catalog import ASK_AGAIN, FAMILIES, TYPES, Entry, offered
from .lora_grid import link_lora
from .lora_tests import LoraTest, plain_name
from .prompts import design_edit_prompt
from .rating import ADULT_ONLY, Check, design_check, minor_request, minor_tags
from .store import _retry
from .tags import is_count_tag, normalize, split_tags
from .workflow import chain_loras, set_input

if TYPE_CHECKING:
    from .pipeline import Pipeline

log = logging.getLogger("chargen.designer")

KEY = "design:"  # job keys are "design:<name>": the queue page groups by them
SIZE = (832, 1216)
MAX_COUNT = 8
EDITOR = "Qwen-Image"  # what edits a pinned image, where a render names its checkpoint
HITS = 8  # LoRAs of each family shown to the AI
_WEIGHTED = re.compile(r":\s*\d*\.?\d+\s*\)")  # "(red hair:1.3)"
_UNREAD = "the tagger did not read this image"


# What a LoRA is tested on: nothing that could be its effect. By role; a pose must not be told to stand.
TEST_SCENES = {"design": "full body, standing, looking at viewer, white background", "image": "full body, simple background",
               "background": "full body, standing"}
TEST_SEED = 1


TEST_STOP = 3  # the same failure so many times in a row: the waiting tests stop


class ReadsMinor(AdultsOnlyError):
    """A test picture of a LoRA that is or may be adult reads as a minor."""
    def __init__(self, found: list[str], plain: str = ""):
        super().__init__(f"the LoRA is or may be adult, and its test picture {'without it ' if plain else ''}reads as a minor "
                         f"({', '.join(found)}): chargen does not keep it. The next test draws another")
        self.plain = plain


class TestPlan(NamedTuple):
    """How a LoRA is tested."""
    design: Design
    checkpoint: str
    prompt: str
    negative: str
    seed: int
    plain: str  # the file of the image without it


class Designer:
    def __init__(self, pipeline: "Pipeline"):
        self.pipeline = pipeline
        self.store = DesignStore(pipeline.store.root)
        self._down = -ASK_AGAIN  # when ComfyUI last did not answer
        self._test_failures: list[str] = []
        self._checked: dict[str, tuple[int, list[str]]] = {}  # project -> (its file's time, what _taught found)
        self.tests_stopped: str | None = None  # why the waiting tests do nothing, until the user starts tests again

    # ---------- the adults-only guard ----------
    # An image keeps the rating it was asked for and whether an adult LoRA drew it: its prompt and its picture stay adult
    # when the design's rating is lowered or the LoRA is taken out.
    def entries(self, d: Design) -> dict[str, Entry]:
        """What the catalog knows about the LoRAs of the design and its images, by file; a file that is gone is missing."""
        files = {x.file for x in [*d.loras, *(x for i in d.images for x in self._drew(i))]}
        return {e.file: e for e in self.pipeline.catalog.entries() if e.file in files} if files else {}

    @staticmethod
    def _drew(img: DesignImage) -> list[DesignLora]:
        """The LoRAs an image shows something of: its own, and for an edit those of the image it goes back to."""
        return [*img.loras, *img.origin_loras]

    @classmethod
    def _grown(cls, img: DesignImage, known: dict[str, Entry]) -> bool:
        """Whether an adult LoRA drew it, or one nobody knows (any more)."""
        return img.adult or any(x.file not in known or known[x.file].grown for x in cls._drew(img))

    def _taught(self, e: Entry, lasting: bool = False) -> list[str]:
        """Why a LoRA may not draw for adults only, whatever it is used for; empty: it may. lasting: only what stays true
        (not that its project cannot be read at the moment)."""
        if not e.project:
            return list(e.coded)
        store = self.pipeline.store
        try:  # trained here: the project itself says more than its entry. Pages ask often: kept while the file is the same
            when = (store.dir(e.project) / "project.json").stat().st_mtime_ns
            if (kept := self._checked.get(e.project)) is not None and kept[0] == when:
                return [*e.coded, *kept[1]]
            try:
                self.pipeline.check_lora_project(store.load(e.project), "nsfw", "an adults-only design")
                why = []
            except AdultsOnlyError as err:
                why = [str(err)]
            self._checked[e.project] = when, why
            return [*e.coded, *why]
        except (OSError, ValueError) as err:
            return list(e.coded) if lasting else [*e.coded, f"{e.project}: {err}"]

    def _minor(self, img: DesignImage, known: dict[str, Entry]) -> list[str]:
        """What speaks of a minor in what an image, and those it was edited from, were asked to show, read as, or were
        drawn with."""
        asked = minor_request(img.instruction if img.parent else img.prompt)
        taught = [w for f in dict.fromkeys(x.file for x in self._drew(img)) if f in known for w in self._taught(known[f])]
        return list(dict.fromkeys([*minor_tags(img.tags), *asked, *img.origin_minor, *img.coded, *taught]))

    def image_problem(self, img: DesignImage, known: dict[str, Entry]) -> str:
        """Why an image may not be used for adults only; empty: it may."""
        if found := minor_tags(img.tags):
            return f"the tagger reads it as a minor ({', '.join(found)})"
        if img.unread:
            return "the tagger did not read it"
        found = self._minor(img, known)
        return ("it, an image it was made from or a LoRA that drew it was to show a minor or read as one "
                f"({', '.join(found)})") if found else ""

    @classmethod
    def _adult(cls, d: Design, known: dict[str, Entry], img: DesignImage | None = None) -> bool:
        """Whether the design, or using this image in it, is for adults only."""
        if d.rating in ADULT_ONLY or (img is not None and (img.adult or img.rating in ADULT_ONLY)):
            return True
        return any(known[x.file].grown for x in [*d.enabled(), *(cls._drew(img) if img else [])] if x.file in known)

    def check(self, d: Design, known: dict[str, Entry] | None = None, img: DesignImage | None = None) -> Check:
        """What the guard finds in the design; img: an image that is to be drawn as it was asked for. A LoRA whose file
        is gone is not used, so only its trigger counts."""
        known = self.entries(d) if known is None else known
        look = d.image(d.look)
        adult = any(self._adult(d, known, i) for i in (img, look))
        loras = [*d.enabled(), *(img.loras if img else [])]
        used = [known[f] for f in dict.fromkeys(x.file for x in loras) if f in known]
        said = [("subject", d.subject), ("description", d.description), ("scene", d.scene),
                *((f"trait ({t.group})", t.tag) for t in d.traits),
                *((f"trigger of LoRA {x.title or x.file}", x.trigger) for x in loras), *([("prompt", img.prompt)] if img else [])]
        c = design_check(adult, said, [(e.title, e.coded, None if e.project else list(e.counts)) for e in used])
        for e in used if adult else []:
            c.blocks += [w for w in self._taught(e) if w not in e.coded]
        if look is not None and (why := self.image_blocks(d, known).get(look.id)):  # everything goes on from it
            c.blocks.append(f"the pinned image: {why}")
        c.blocks, c.warnings = list(dict.fromkeys(c.blocks)), list(dict.fromkeys(c.warnings))
        return c

    def guard(self, d: Design, known: dict[str, Entry] | None = None, img: DesignImage | None = None) -> None:
        if blocks := self.check(d, known, img).blocks:
            rating = next((r for r in (d.rating, img.rating if img else "") if r in ADULT_ONLY), "")
            why = f"{rating} designs are" if rating else "a design with an adult LoRA or image is"
            raise AdultsOnlyError(f"{why} adults only: " + "; ".join(blocks))

    def image_blocks(self, d: Design, known: dict[str, Entry] | None = None) -> dict[str, str]:
        """Why images may not be used any further, by their id. Here a LoRA nobody knows (any more) counts as adult."""
        out = {}
        for i in d.images:
            if i.status != "done":
                continue
            known = self.entries(d) if known is None else known
            if self._strict(d, known, i) and (problem := self.image_problem(i, known)):
                out[i.id] = problem + (": it has to, before an adults-only design can use it" if i.unread and not minor_tags(i.tags)
                                       else ": it cannot be used in an adults-only design")
        return out

    def warnings(self, d: Design, known: dict[str, Entry] | None = None) -> list[str]:
        """What to look at before rendering; never blocking."""
        known, catalog = self.entries(d) if known is None else known, self.pipeline.catalog
        out = [f"{FAMILIES[f]}: {n} LoRAs at once. " + ("Check that they go together" if n == MANY_LORAS else
               f"More than {MANY_LORAS} is at your own risk") for f in FAMILIES if (n := len(d.enabled(f))) >= MANY_LORAS]
        if d.enabled() and catalog.unknown:
            out.append(f"nothing is known about the LoRAs now: {catalog.unknown}")
        out += [c for c in design_chat.clashes(d, known) if " character LoRAs" in c]  # the others can be meant
        for x in d.enabled():
            if x.file in known:
                out += [w for w in [self._changed(x, known[x.file])] if w]
            elif not catalog.unknown:
                out.append(f"LoRA {x.title or x.file} is left out: {catalog.why_missing(x.file)}")
        texts = [*(t.tag for t in d.traits), *split_tags(d.scene), *(t for x in d.enabled() for t in split_tags(x.trigger))]
        if weighted := [t for t in texts if _WEIGHTED.search(t)]:
            out.append(f"weights are not used here, they are read as text: {', '.join(weighted)}")
        return out + self.check(d, known).warnings

    @staticmethod
    def _changed(x: DesignLora, e: Entry) -> str | None:
        """What the catalog says differently since the LoRA was added."""
        if e.family and e.family != x.family:
            return f"LoRA {x.title or x.file} is left out: it is listed as {FAMILIES[e.family]} now. Remove it and add it again"
        if e.project and e.trigger and normalize(e.trigger) not in (normalize(t) for t in split_tags(x.trigger)):
            return f"LoRA {x.title or x.file} was trained with the trigger {e.trigger}, the design uses {x.trigger or 'none'}"
        return None

    # ---------- changes ----------
    def lora_of(self, eid: str) -> Change:
        """The change that adds a LoRA of the catalog; PipelineError when it may not be used."""
        e = self.pipeline.catalog.get(eid)
        if e is None:
            unknown = self.pipeline.catalog.unknown
            raise PipelineError(f"the LoRAs cannot be read: {unknown}" if unknown else "this LoRA is not in the catalog any more")
        if not offered(e):
            why = (f"its tags or texts name {', '.join(e.minors)}" if e.minors else "it is hidden" if e.hidden
                   else "choose its family on the LoRAs page first")
            raise PipelineError(f"LoRA {e.title} cannot be used: {why}")
        return Change(kind="lora", after=design_chat.lora_of(e, by="user").model_dump())

    def change(self, name: str, what: str, make) -> None:
        """Make the changes make(design) returns, as one version; PipelineError when one does not fit."""
        def run(d: Design) -> None:
            try:
                refused = apply(d, make(d), what)
            except ValidationError as e:
                refused = [f"{err['loc'][-1] if err['loc'] else 'value'}: {err['msg']}" for err in e.errors()[:1]]
            except ChangeError as e:
                refused = [str(e)]
            if refused:
                raise PipelineError("; ".join(refused))
        self.store.update(name, run)

    def pin(self, name: str, iid: str | None) -> None:
        """The image everything goes on from; None: none."""
        def run(d: Design) -> None:
            if iid is not None:
                img = d.image(iid)
                if img is None or img.status != "done":
                    raise PipelineError("this image is not there (any more)")
                if why := self.image_blocks(d).get(iid):
                    raise AdultsOnlyError(f"this image cannot be pinned: {why}")
            d.look = iid
            record(d, "pinned an image" if iid else "no image pinned")
        self.store.update(name, run)

    def delete_image(self, name: str, iid: str) -> None:
        def run(d: Design) -> str | None:
            if (img := d.image(iid)) is None:
                return None
            if img.status == "queued":
                raise PipelineError("this image is still waiting or rendering: cancel it on the queue page")
            d.images = [i for i in d.images if i is not img]
            if d.look == iid:
                d.look = None
                record(d, "the pinned image was deleted")
            return img.path
        if path := self.store.update(name, run):
            file = self.store.image_dir(name) / path
            try:
                _retry(lambda: file.unlink(missing_ok=True))
            except OSError:  # open in another program: it is out of the design all the same
                log.warning("could not delete %s", file, exc_info=True)

    # ---------- drawing ----------
    def checkpoints(self, fresh: bool = False) -> dict[str, list[str]]:
        """The models ComfyUI has for each family; empty lists while it does not answer. fresh: ask now."""
        none = {"illustrious": [], "anima": []}
        if fresh:
            self.pipeline.__dict__.pop("_unets", None)
        elif self.pipeline.catalog.down or time.monotonic() - self._down < ASK_AGAIN:
            return none  # asking a ComfyUI that is down costs seconds each time
        try:
            listed = {"illustrious": self.pipeline.source_checkpoints(), "anima": self.pipeline.render_models().get("anima", [])}
            self._down = -ASK_AGAIN
            return listed
        except Exception:
            log.info("could not read ComfyUI's checkpoints", exc_info=True)
            self._down = time.monotonic()
            return none

    def checkpoint(self, d: Design, family: str, listed: list[str]) -> str:
        """The one to render with unless another is chosen: the last used, else the workflow's own."""
        template = self.pipeline.wf.sdxl_lora if family == "illustrious" else None
        own = (backends.ANIMA.default_model if template is None else
               next(n["inputs"]["ckpt_name"] for n in template.values() if "ckpt_name" in n["inputs"]))
        wanted = [d.checkpoints.get(family, ""), own]
        return next((w for w in wanted if w and (w in listed or not listed)), listed[0] if listed else own)

    def queue_render(self, name: str, checkpoints: dict[str, str], count: int, seed: int | None = None) -> list[str]:
        """New images for each family in checkpoints, with the same seeds, as the design is now; returns their ids: the
        caller queues render for each."""
        if not checkpoints:
            raise PipelineError("choose at least one model family")
        if not 1 <= count <= MAX_COUNT:
            raise PipelineError(f"1 to {MAX_COUNT} images at once")
        listed = self.checkpoints()
        for family, model in checkpoints.items():
            if family not in FAMILIES:
                raise PipelineError(f"no model family {family}")
            if not model or (listed[family] and model not in listed[family]):
                raise PipelineError(f"ComfyUI does not have {model or 'a checkpoint'} for {FAMILIES[family]}")
        seed = random.randrange(2**32) if seed is None else seed

        def run(d: Design) -> list[str]:
            known = self.entries(d)
            self.guard(d, known)
            d.checkpoints = d.checkpoints | checkpoints
            new = []
            for family, model in checkpoints.items():
                prompt, negative = build_prompt(d, family)
                adult = any(x.file not in known or known[x.file].grown for x in d.enabled(family))
                new += [DesignImage(id=new_id("i"), family=family, checkpoint=model, loras=d.enabled(family), prompt=prompt,
                                    traits=[t.tag for g in GROUPS for t in d.traits if t.group == g], scene=d.scene,
                                    negative=negative, seed=seed + i, version=d.version, rating=d.rating,
                                    adult=adult) for i in range(count)]
            d.images = [*d.images, *new]
            return [i.id for i in new]
        return self.store.update(name, run)

    # ---------- edits of the pinned image ----------
    def queue_edit(self, name: str, instruction: str, count: int, seed: int | None = None, of: str = "") -> list[str]:
        """Change one thing on the pinned image and keep the rest (Qwen-Image); returns the new images' ids: the caller
        queues render for each. of: the image the user saw pinned."""
        instruction = " ".join(instruction.split())
        if not instruction:
            raise PipelineError("write what to change on the pinned image")
        if len(instruction) > design_chat.MAX_INSTRUCTION:
            raise PipelineError(f"an edit has at most {design_chat.MAX_INSTRUCTION} characters")
        if not 1 <= count <= MAX_COUNT:
            raise PipelineError(f"1 to {MAX_COUNT} images at once")
        seed = random.randrange(2**32) if seed is None else seed

        def run(d: Design) -> list[str]:
            look, known = d.image(d.look), self.entries(d)
            if look is None:
                raise PipelineError("pin the image to change first")
            if of and of != look.id:
                raise PipelineError("another image is pinned now: look at it and try again")
            first = seed if look.seed not in range(seed, seed + count) else look.seed + 1  # its noise would add up (trial 3)
            new = [DesignImage(id=new_id("i"), family=look.family, checkpoint=EDITOR, prompt=design_edit_prompt(instruction),
                               traits=[t.tag for g in GROUPS for t in d.traits if t.group == g], scene=look.scene, seed=first + i,
                               version=d.version, rating=highest(d.rating, look.rating), adult=self._grown(look, known),
                               parent=look.id, instruction=instruction, origin_loras=self._drew(look),
                               origin_minor=self._minor(look, known)) for i in range(count)]
            self._edit_guard(d, known, new[0])
            d.images = [*d.images, *new]
            return [i.id for i in new]
        return self.store.update(name, run)

    def _edit_guard(self, d: Design, known: dict[str, Entry], img: DesignImage) -> DesignImage:
        """The image an edit starts from, when both may be used."""
        before = d.image(img.parent)
        if before is None or before.status != "done":
            raise PipelineError("the image this edit starts from was deleted")
        self.guard(d, known, img)
        if why := self.image_blocks(d, known).get(before.id):
            raise AdultsOnlyError(f"this image cannot be edited: {why}")
        if (found := minor_request(img.instruction)) and self._strict(d, known, d.image(d.look), before, img):
            raise AdultsOnlyError(f"this design is adults only, the edit names: {', '.join(found)}")
        return before

    def _edited(self, name: str, d: Design, known: dict[str, Entry], img: DesignImage) -> bytes:
        pipe = self.pipeline
        if (before := d.image(img.parent)) is not None:  # more may be known than when it was asked for
            img.adult = before.adult or any(known[x.file].grown for x in img.origin_loras if x.file in known)
            img.origin_minor = self._minor(before, known)
            self._set(name, img.id, adult=img.adult, origin_minor=img.origin_minor)
        before = self._edit_guard(d, known, img)
        file = self.store.image_dir(name) / before.path
        ref = pipe.comfy.upload_image(file, f"chargen_design_{name}_{file.name}")
        return pipe._render(pipe.wf.sheet, img.prompt, [ref], SIZE, img.seed, lambda pid: self._set(name, img.id, job_id=pid))

    # ---------- what an image shows differently ----------
    def words(self) -> frozenset[str] | None:
        """What the tagger can read, without waiting for a ComfyUI that is down."""
        pipe = self.pipeline
        if getattr(pipe, "_tagger_words", None) is None and (pipe.catalog.down or time.monotonic() - self._down < ASK_AGAIN):
            return None
        return pipe.tagger_words()

    def take_over(self, name: str, iid: str, add: list[str], remove: list[str]) -> None:
        """Traits from what the tagger sees on an image, as the user clicked them."""
        words = self.words()

        def make(d: Design) -> list[Change]:
            img = d.image(iid)
            missing, extra = differences(d, img, words) if img else ([], [])
            group = {t: g for g, t in extra}
            if not (add or remove) or any(t not in group for t in add) or any(t not in missing for t in remove):
                raise ChangeError("this difference is not there any more")
            return [*(remove_trait(d, t) for t in remove), *(trait_change(d, group[t], t, "user") for t in add)]
        self.change(name, ("as the image shows: " + ", ".join([*(f"+ {t}" for t in add), *(f"- {t}" for t in remove)]))[:120], make)

    # ---------- a project made from it ----------
    def project_rating(self, d: Design, known: dict[str, Entry] | None = None) -> str:
        """The design's, or higher when its pinned image is: the project is made of that image."""
        look = d.image(d.look)
        if look is None:
            return d.rating
        known = self.entries(d) if known is None else known
        return highest(d.rating, look.rating, "nsfw" if self._grown(look, known) else "safe")

    def make_project(self, name: str, project: str) -> str:
        """A character project with the pinned image as its illustration and the traits as its bible; returns its name."""
        project, made = project.strip(), []

        def run(d: Design) -> None:
            if (look := d.image(d.look)) is None:
                raise PipelineError("pin the image the project is made of first")
            known = self.entries(d)
            rating = self.project_rating(d, known)
            self.guard(d.model_copy(update={"rating": rating}), known)
            try:
                data = (self.store.image_dir(d.name) / look.path).read_bytes()
            except OSError as e:
                raise PipelineError(f"the pinned image cannot be read: {e}")
            try:
                self.pipeline.store.create_designed(project, data, design_bible(d, default_trigger(project)), rating, d.name,
                                                    self.image_problem(look, known))
            except FileExistsError:
                raise PipelineError(f"a project named {project} exists already")
            except ValueError as e:
                raise PipelineError(str(e))
            made.append(project)
            d.project = project
        try:
            self.store.update(name, run)
        except OSError as e:  # the design could not be saved: without its project it can be tried again
            if made:
                self.pipeline.store.delete(project)
            elif isinstance(e, FileNotFoundError):  # the design was deleted
                raise
            raise PipelineError(f"the project could not be made: {e}")
        return project

    def retry(self, name: str, iid: str) -> bool:
        """Queue a failed image again, as it was asked for; False when it did not fail (any more)."""
        def run(d: Design) -> bool:
            if (img := d.image(iid)) is None or img.status != "failed":
                return False
            self._edit_guard(d, self.entries(d), img) if img.parent else self.guard(d, img=img)
            img.status, img.error, img.job_id = "queued", None, None
            return True
        return self.store.update(name, run)

    def _set(self, name: str, iid: str, **fields) -> bool:
        """False when the image (or the design) is gone."""
        def run(d: Design) -> bool:
            if (img := d.image(iid)) is None:
                return False
            for k, v in fields.items():
                setattr(img, k, v)
            return True
        try:
            return self.store.update(name, run)
        except FileNotFoundError:
            return False

    def _files(self, loras: list[DesignLora], there: dict[str, Entry]) -> tuple[list[tuple[str, float]], list[str]]:
        """((ComfyUI's name, strength) of each LoRA, what is not as it was asked for). Own LoRAs are linked into its folder."""
        out, gone = [], []
        listed = set(self.pipeline._names("LoraLoader", "lora_name")) if loras else set()
        for x in loras:
            e = there.get(x.file)
            said = self._changed(x, e) if e is not None else None
            if e is not None and e.family not in ("", x.family):
                gone.append(said)
                continue
            if e is not None and e.project:
                p = self.pipeline.store.load(e.project)
                path, problem = self.pipeline.chosen_lora(e.project, p)
                if problem is None:
                    roots = self.pipeline.comfy.folder_paths().get("loras", [])
                    out.append((link_lora(path, roots, e.project, p.lora.run_id), x.strength))
                    gone += [said] if said else []
                    continue
            elif e is not None and x.file in listed:
                out.append((x.file, x.strength))
                continue
            gone.append(f"drawn without LoRA {x.title or x.file}: {self.pipeline.catalog.why_missing(x.file)}")
        return out, gone

    def _draw(self, family: str, checkpoint: str, prompt: str, negative: str, seed: int, loras: list[tuple[str, float]],
              on_queued=None) -> bytes:
        pipe, sdxl = self.pipeline, family == "illustrious"
        wf = chain_loras(pipe.wf.sdxl_lora if sdxl else pipe.wf.test, loras)
        set_input(wf, *(("IN_CHECKPOINT", "ckpt_name") if sdxl else ("IN_MODEL", "unet_name")), checkpoint)
        for title, field, value in (("IN_PROMPT", "text", prompt), ("IN_NEGATIVE", "text", negative),
                                    ("IN_LATENT", "width", SIZE[0]), ("IN_LATENT", "height", SIZE[1]), ("IN_SEED", "seed", seed)):
            set_input(wf, title, field, value)
        files = pipe._run_gpu(wf, on_queued=on_queued).images.get("OUT_IMAGE")
        if not files:
            raise PipelineError("the workflow produced no OUT_IMAGE")
        return pipe.comfy.download(files[0])

    def render(self, key: str, iid: str) -> None:
        """Worker job: one image, from what was written down when it was asked for."""
        from .pipeline import ERRORS
        name, pipe = key.removeprefix(KEY), self.pipeline
        try:
            try:
                d = self.store.load(name)
            except FileNotFoundError:  # deleted while this waited
                return
            img = d.image(iid)
            if img is None or img.status != "queued":
                return
            if img.loras or img.parent and (d.loras or any(self._drew(i) for i in (img, d.image(d.look)) if i)):
                pipe.catalog.entries(fresh=True, wait=True)  # what is known about the LoRAs may have changed while it waited
                if pipe.catalog.problem:
                    raise PipelineError(f"the LoRAs cannot be checked: {pipe.catalog.problem}")
            known = self.entries(d)
            if img.parent:
                self._finish(name, img, self._edited(name, d, known, img), [])
                return
            self.guard(d, known, img)
            img.adult = any(known[x.file].grown for x in img.loras if x.file in known)
            coded = list(dict.fromkeys(w for x in img.loras if x.file in known for w in self._taught(known[x.file], True)))
            self._set(name, iid, adult=img.adult, coded=coded)
            loras, flags = self._files(img.loras, known)
            data = self._draw(img.family, img.checkpoint, img.prompt, img.negative, img.seed, loras,
                              lambda pid: self._set(name, iid, job_id=pid))
            self._finish(name, img, data, flags)
        except Exception as e:  # whatever happens, the image must not stay "queued"
            if not isinstance(e, (*ERRORS, ValueError)):
                log.exception("unexpected error rendering %s of design %s", iid, name)
            try:
                self._set(name, iid, status="failed", error=str(e) or type(e).__name__)
            except Exception:
                log.exception("could not record the failure of %s of design %s", iid, name)

    def _finish(self, name: str, img: DesignImage, data: bytes, flags: list[str]) -> None:
        out = self.store.image_dir(name) / f"{img.id}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        try:  # best effort: a failed tagger pass must never fail the render it describes
            read = self._read(name, img)
        except Exception:
            log.warning("tagger pass failed for %s of design %s", img.id, name, exc_info=True)
            read = {"unread": True}
            flags = [*flags, _UNREAD]
        if not self._set(name, img.id, status="done", path=out.name, error=None, flags=flags, **read):
            out.unlink(missing_ok=True)  # deleted while it rendered
            if not any(out.parent.iterdir()):
                out.parent.rmdir()

    def _read(self, name: str, img: DesignImage) -> dict:
        """What the tagger sees on the image, as fields of it."""
        file = self.store.image_dir(name) / f"{img.id}.png"
        tags = split_tags(self.pipeline._read_tags(self.pipeline.comfy.upload_image(file, f"chargen_design_{name}_{file.name}")))
        return {"tags": tags, "unread": False}

    def read(self, key: str, iid: str) -> None:
        """Worker job: the tagger pass again for an image it did not read."""
        name = key.removeprefix(KEY)
        try:
            img = self.store.load(name).image(iid)
        except FileNotFoundError:  # deleted while this waited
            return
        if img is None or img.status != "done" or not img.unread:
            return
        read = self._read(name, img)
        self._set(name, iid, **read, flags=[f for f in img.flags if f != _UNREAD])

    # ---------- test images of LoRAs ----------
    @staticmethod
    def _people(e: Entry) -> list[str]:
        """Who its pictures show, as count tags, most frequent first: an own LoRA says it, others by their training tags
        or trained words."""
        if e.people:
            return list(e.people)
        top = max(e.counts.values(), default=0)
        found = sorted((t for t in e.counts if is_count_tag(t) and t != "solo" and e.counts[t] >= 0.3 * top), key=lambda t: -e.counts[t])
        return found or [t for t in e.more_tags if is_count_tag(t) and t != "solo"]

    def test_plan(self, e: Entry, listed: dict[str, list[str]]) -> TestPlan:
        """The same question as a design with nothing but this LoRA. Tested again with the same settings, or after a
        refused picture: another seed."""
        people = self._people(e)
        subject = next((t for t in people if t in ("1girl", "1boy", "1other")), "1girl")
        others = [t for t in people if t != subject] if e.role == "image" and e.type != "background" else []
        if others and subject not in people:  # "2girls": there is no single subject
            subject, others = "", people
        x = design_chat.lora_of(e).model_copy(update={"strength": round(e.test_strength, 2)})
        d = Design(name="test", rating="nsfw" if e.adult else "safe", scene=", ".join([*others, TEST_SCENES[e.test_kind]]),
                   subject=subject or "1girl", loras=[x])
        checkpoint = self.checkpoint(d, e.family, listed[e.family])
        prompt, negative = build_prompt(d, e.family)
        if not subject:
            prompt = prompt.replace("1girl, ", "", 1)
        t, saved = e.test, self.pipeline.catalog.tests.saved()
        same = e.tested and not e.outdated and (t.checkpoint, t.prompt, t.negative) == (checkpoint, prompt, negative)
        seed = max(t.seed if same else 0, t.tried if t else 0) + TEST_SEED
        while plain_name(checkpoint, prompt, negative, seed) in saved.bad:
            seed += 1
        return TestPlan(d, checkpoint, prompt, negative, seed, plain_name(checkpoint, prompt, negative, seed))

    def start_tests(self) -> None:
        """The user asks for tests: those that were stopped may run again."""
        self.tests_stopped, self._test_failures = None, []

    def test_images(self, entries: list[Entry], listed: dict[str, list[str]]) -> int:
        """How many images the tests of these LoRAs need."""
        return len(entries) + len({self.test_plan(e, listed).plain for e in entries} - self.pipeline.catalog.tests.saved().plain.keys())

    def test_lora(self, key: str, eid: str) -> None:
        """Worker job (key: SORT_KEY): one LoRA, with and without it. A cancelled one notes nothing. The same failure
        TEST_STOP times in a row stops the waiting tests: it would hit them all."""
        from .pipeline import ERRORS
        if self.tests_stopped:
            return
        catalog = self.pipeline.catalog
        known = {e.id: e for e in catalog.entries(fresh=True, wait=True)}
        if catalog.problem:
            raise PipelineError(f"the LoRAs cannot be read: {catalog.problem}")
        catalog.prune_tests()
        if (e := known.get(eid)) is None or not offered(e):  # gone, or hidden meanwhile
            return
        plan = None
        try:
            listed = self.checkpoints(fresh=True)
            if not listed[e.family]:
                raise PipelineError(f"ComfyUI lists no model for {FAMILIES[e.family]} (now)")
            plan = self.test_plan(e, listed)
            self._test(e, plan)
            self._test_failures = []
        except Exception as err:
            if isinstance(err, JobFailed) and str(err) == "cancelled":
                raise
            if not isinstance(err, (*ERRORS, ValueError)):
                log.exception("unexpected error testing %s", e.file)
            why = str(err) or type(err).__name__
            same = f"{type(err).__name__}: {re.sub(r'0x[0-9a-f]+|[0-9a-f]{8,}(?:-[0-9a-f]+)*|\d+', '#', why)}"  # ids differ each time
            refused = isinstance(err, ReadsMinor)
            catalog.tests.fail(e.file, why, plan.seed if refused else 0, err.plain if refused else "")
            if not isinstance(err, AdultsOnlyError):  # about this LoRA only
                self._test_failures = [*self._test_failures[-(TEST_STOP - 1):], same]
                if len(self._test_failures) == TEST_STOP and len(set(self._test_failures)) == 1:
                    self.tests_stopped = f"{TEST_STOP} tests in a row failed the same way, the others were not started: {why}"

    def _test(self, e: Entry, plan: TestPlan) -> None:
        tests = self.pipeline.catalog.tests
        x = plan.design.loras[0]
        self.guard(plan.design, {e.file: e})
        loras, flags = self._files([x], {e.file: e})
        if not loras:
            raise PipelineError("; ".join(flags) or "its file cannot be used")
        name = f"{new_id('t')}.png"
        with tests.drawing(name, plan.plain):
            self._test_pair(e, plan, name, loras, flags)

    def _test_pair(self, e: Entry, plan: TestPlan, name: str, loras: list[tuple[str, float]], flags: list[str]) -> None:
        tests, x = self.pipeline.catalog.tests, plan.design.loras[0]
        if (before := tests.saved().plain.get(plan.plain)) is None or not (tests.dir / plan.plain).is_file():
            before = self._test_image(e, plan, plan.plain, [])
        elif e.grown and (found := minor_tags(before)):
            raise ReadsMinor(found, plan.plain)
        tags = self._test_image(e, plan, name, loras)
        added = [t for t in tags if t not in before and not is_count_tag(t)]
        tests.keep(e.file, LoraTest(
            checkpoint=plan.checkpoint, prompt=plan.prompt, negative=plan.negative, seed=plan.seed, strength=x.strength,
            trigger=e.trigger, version=e.version, kind=e.test_kind, image=name, plain=plan.plain, adult=e.grown, flags=flags,
            minor=minor_tags([*before, *tags]), added=sorted(added, key=lambda t: -e.counts.get(t, 0)),
            missing=[t for t in before if t not in tags and not is_count_tag(t)]), before)

    def _test_image(self, e: Entry, plan: TestPlan, name: str, loras: list[tuple[str, float]]) -> list[str]:
        """Draw and read one; what the tagger cannot read, or may not be kept, is deleted."""
        data = self._draw(e.family, plan.checkpoint, plan.prompt, plan.negative, plan.seed, loras)
        path = self.pipeline.catalog.tests.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        try:
            tags = [normalize(t) for t in split_tags(self.pipeline._read_tags(self.pipeline.comfy.upload_image(path, f"chargen_lora_{name}")))]
            if e.grown and (found := minor_tags(tags)):
                raise ReadsMinor(found, name if name == plan.plain else "")
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return tags

    # ---------- the chat ----------
    def queue_message(self, name: str, text: str, image: str | None = None, only_suggest: bool = False) -> str:
        """What the user says, with an image of the design; returns its id: the caller queues answer for it."""
        text = text.strip()
        if not text:
            raise PipelineError("write a message first")
        if len(text) > design_chat.MAX_MESSAGE:
            raise PipelineError(f"a message has at most {design_chat.MAX_MESSAGE} characters")

        def run(d: Design) -> str:
            if any(m.open for m in d.messages):
                raise PipelineError("the last message has no answer yet")
            self._say(d, text, image)
            d.messages = [*d.messages, m := Message(text=text, image=image, only_suggest=only_suggest)]
            return m.id
        return self.store.update(name, run)

    def _strict(self, d: Design, known: dict[str, Entry], *images: DesignImage | None) -> bool:
        """Whether the design, with these images, counts as adults only for what is said, changed or used in it. A LoRA
        nobody knows (it is gone, or ComfyUI is down) counts as adult, also when it drew one of the images."""
        shown = [i for i in images if i is not None]
        return (any(self._adult(d, known, i) for i in (None, *shown))
                or any(x.file not in known for x in [*d.enabled(), *(x for i in shown for x in self._drew(i))]))

    def _refused(self, before: Design, after: Design, c: Change, known: dict[str, Entry] | None = None) -> str:
        """Why a change of the chat may not be made, or taken back: it would bring something into an adults-only design
        that must not be there, whatever is wrong with the design already."""
        known = self.entries(after) if known is None else known
        old = set(self.check(before, known).blocks)
        found = [b for b in self.check(after, known).blocks if b not in old]
        if not found and c.after and self._strict(after, known, after.image(after.look)):
            texts = [v for k in ("tag", "text", "trigger") if (v := c.after.get(k)) and v != (c.before or {}).get(k)]
            found = [w for t in texts for w in (*minor_request(t), *minor_tags(split_tags(t)))]
        return f"adults only, {'; '.join(dict.fromkeys(found))}" if found else ""

    def _say(self, d: Design, text: str, image: str | None) -> None:
        """The guard for a message: what it asks for would end up in the design."""
        known = self.entries(d)
        if found := minor_request(text):
            if self._strict(d, known, d.image(d.look), d.image(image)):
                drew = [x for i in (d.image(d.look), d.image(image)) if i for x in self._drew(i)]
                unknown = [x.title or x.file for x in [*d.enabled(), *drew] if x.file not in known]
                why = f" (nothing is known about the LoRA {unknown[0]} now, so it counts as adult)" if unknown else ""
                raise AdultsOnlyError(f"this design is adults only{why}, the message names: {', '.join(found)}")
        if image is not None:
            img = d.image(image)
            if img is None or img.status != "done":
                raise PipelineError("this image is not there (any more)")
            if why := self.image_blocks(d, known).get(image):
                raise AdultsOnlyError(f"this image cannot be shown to the AI: {why}")

    def retry_message(self, name: str, mid: str) -> bool:
        """Ask again for a message that failed; False when it did not (any more)."""
        def run(d: Design) -> bool:
            if (m := d.message(mid)) is None or m.status != "failed":
                return False
            if any(x.open for x in d.messages):
                raise PipelineError("the last message has no answer yet")
            self._say(d, m.text, m.image)
            m.status, m.error = "queued", None
            return True
        return self.store.update(name, run)

    def _message(self, name: str, mid: str, **fields) -> bool:
        """False when the message (or the design) is gone."""
        def run(d: Design) -> bool:
            if (m := d.message(mid)) is None:
                return False
            for k, v in fields.items():
                setattr(m, k, v)
            return True
        try:
            return self.store.update(name, run)
        except FileNotFoundError:
            return False

    def answer(self, key: str, mid: str) -> None:
        """Worker job: two questions, what to search for and then the answer. Nothing of the design changes before the
        whole answer is there and checked."""
        from .pipeline import ERRORS
        name = key.removeprefix(KEY)
        try:
            try:
                d = self.store.load(name)
            except FileNotFoundError:  # deleted while this waited
                return
            m = d.message(mid)
            if m is None or m.status != "queued":
                return
            self._message(name, mid, status="running")
            everything = {e.file: e for e in self.pipeline.catalog.entries(fresh=True, wait=True)}
            self._say(d, m.text, m.image)  # the rating, or what is known about a LoRA, may have changed while it waited
            hits, note = self._hits(d, m, everything)
            question, hits = design_chat.chat_question(d, everything, m, hits, note, self._strict(d, everything, d.image(d.look)))
            said = self._ask_chat(question, d, m, hits, self._adult(d, everything))
            self.store.update(name, lambda now: self._take(now, mid, said, everything, d.look))
        except Exception as e:  # whatever happens, the message must not stay open
            if isinstance(e, BasaltStopped):
                e = PipelineError("cancelled")
            elif not isinstance(e, (*ERRORS, ValueError, RuntimeError)):
                log.exception("unexpected error answering in design %s", name)
            try:
                self._message(name, mid, status="failed", error=str(e) or type(e).__name__)
            except Exception:
                log.exception("could not record the failure of a message of design %s", name)

    def close_message(self, name: str, mid: str, error: str) -> None:
        """An open message fails: its job is gone. One that has its answer stays."""
        def run(d: Design) -> None:
            if (m := d.message(mid)) is not None and m.open:
                m.status, m.error = "failed", error
        try:
            self.store.update(name, run)
        except FileNotFoundError:
            pass

    def _ask(self, question: str, d: Design, m: Message, **options) -> str:
        self.pipeline._llm_turn()
        self._say(self.store.load(d.name), m.text, m.image)  # freeing the graphics card and the question before took a while
        return self.pipeline.llm.ask(question, **options)

    def _hits(self, d: Design, m: Message, known: dict[str, Entry]) -> tuple[list[Entry], str]:
        """LoRAs that may help with the message, the same number of both families; and what the AI should know."""
        if why := self.pipeline.catalog.unknown:
            return [], f"The LoRA library cannot be read now ({why}): say so when a LoRA would be needed."
        strict = self._strict(d, known, d.image(d.look))
        text = self._ask(design_chat.search_question(d, known, m, strict), d, m, max_tokens=design_chat.SEARCH_TOKENS,
                         system=CHAT_SEARCH, schema=search_schema(list(TYPES)))
        terms, types = design_chat.read_search(text, m.text)
        if not terms:
            return [], ""
        found = [[e for e in self.pipeline.catalog.search(terms, types, family, 3 * HITS + len(d.loras))
                  if offered(e) and d.lora(e.file) is None and not (strict and e.coded)] for family in FAMILIES]
        hits = [e for pair in zip_longest(*(f[:HITS] for f in found)) for e in pair if e is not None]
        return hits, "" if hits else f"The library has no LoRA for: {', '.join(terms)}."

    def _ask_chat(self, question: str, d: Design, m: Message, hits: list[Entry], adult: bool) -> design_chat.Answer:
        image = self.store.image_dir(d.name) / d.image(m.image).path if m.image and d.image(m.image) else None
        options = {"image": image, "max_tokens": design_chat.ANSWER_TOKENS, "system": chat_system(bool(d.look)),
                   "schema": chat_schema(list(GROUPS), bool(d.look))}
        read = lambda text: design_chat.read_answer(text, d, hits, adult, m.only_suggest)
        try:
            text = self._ask(question, d, m, think=True, **options)
        except BasaltStopped:
            raise
        except BasaltError as e:  # it may have thought until there was no room for the answer
            log.info("the chat's question failed, asked again without thinking: %s", e)
            text = ""
        if (said := read(text)) is None:
            said = read(self._ask(question, d, m, **options))
        if said is None:
            raise PipelineError("the AI gave no usable answer")
        if said.rejected:
            try:
                again = read(self._ask(design_chat.once_more(question, said.rejected), d, m, **options))
            except BasaltStopped:
                raise
            except BasaltError as e:  # the first answer is still good
                log.info("the chat's second answer failed: %s", e)
                again = None
            size = lambda a: len(a.changes) + len(a.suggestions)
            if again is not None and len(again.rejected) < len(said.rejected) and size(again) >= size(said):
                return again
        return said

    def _take(self, d: Design, mid: str, said: design_chat.Answer, known: dict[str, Entry],
              look: str | None) -> None:
        """Write the answer into the design as it is now: the user may have changed it meanwhile, and what does not fit
        any more is left out. So is whatever an adults-only design must not have. look: the image pinned when it was asked."""
        m = d.message(mid)
        if m is None or m.status != "running":  # cancelled, or deleted
            return
        made, ask, rejected, work = [], [], list(said.rejected), d.model_copy(deep=True)
        for c, agreed in [*((c, True) for c in said.changes), *((c, False) for c in said.suggestions)]:
            trial = work.model_copy(deep=True)
            try:
                make_change(trial, c)
            except ValueError as e:
                rejected.append(str(e))
                continue
            if why := self._refused(work, trial, c, known):
                rejected.append(f"{c.text()}: {why}")
                continue
            if agreed:
                work = trial
            (made if agreed else ask).append(c)
        if made:
            apply(d, made, f"chat: {m.text}"[:120])
        m.status, m.error, m.reply, m.render = "done", None, said.reply, said.render
        m.edit, m.edit_of = "", None
        if said.edit and (found := minor_request(said.edit)) and self._strict(d, known):
            rejected.append(f"an edit: adults only, {'; '.join(found)}")
        else:
            m.edit, m.edit_of = said.edit, look if said.edit else None
        m.changes, m.suggestions, m.rejected = made, ask, rejected

    def undo_message(self, name: str, mid: str, cid: str = "") -> None:
        """Take back one change of an answer, or all of them. What was changed since stays, and is said."""
        def run(d: Design) -> list[str]:
            m = d.message(mid)
            if m is None or not (changes := [c for c in m.changes if not c.undone and cid in ("", c.id)]):
                raise PipelineError("there is nothing to undo (any more)")
            return undo(d, changes, f"undone: {changes[0].text() if len(changes) == 1 else m.text}"[:120], self._refused)
        if refused := self.store.update(name, run):
            raise PipelineError("not undone: " + "; ".join(refused))

    def agree(self, name: str, mid: str, cid: str) -> None:
        """Make a change the chat suggested, or one that was undone."""
        def run(d: Design) -> None:
            m = d.message(mid)
            c = next((c for c in (*m.suggestions, *(c for c in m.changes if c.undone)) if c.id == cid), None) if m else None
            if c is None:
                raise PipelineError("this suggestion is not there (any more)")
            try:
                make_change(trial := d.model_copy(deep=True), c)
                if why := self._refused(d, trial, c):
                    raise AdultsOnlyError(f"{c.text()}: {why}")
                make_change(d, c)
            except ValueError as e:
                raise PipelineError(str(e))
            c.undone = False
            if c in m.suggestions:
                m.suggestions, m.changes = [x for x in m.suggestions if x is not c], [*m.changes, c]
            record(d, f"agreed: {c.text()}"[:120])
        self.store.update(name, run)

    def cancelled(self, job) -> None:
        """Worker cleanup hook: nothing stays "queued" after its job was cancelled."""
        if getattr(job.fn, "__name__", "") == "answer" and len(job.args) == 2:
            self.close_message(job.args[0].removeprefix(KEY), job.args[1], "cancelled")
        if getattr(job.fn, "__name__", "") == "render" and len(job.args) == 2:
            self._fail(job.args[0].removeprefix(KEY), "cancelled", job.args[1])

    def _fail(self, name: str, error: str, iid: str | None = None) -> None:
        """Queued images (one, or all) become failed ones."""
        def run(d: Design) -> None:
            for i in d.images:
                if i.status == "queued" and iid in (None, i.id):
                    i.status, i.error = "failed", error
        try:
            self.store.update(name, run)
        except FileNotFoundError:
            pass

    def reconcile(self) -> None:
        """At startup: no worker job survives a restart."""
        for name in self.store.names():
            try:
                d = self.store.load(name)
                if d.busy():
                    self._fail(name, "interrupted - render again")
                for m in d.messages:
                    if m.open:
                        self.close_message(name, m.id, "interrupted - ask again")
            except Exception:  # one broken design must not keep the server from starting
                log.exception("could not reconcile design %s", name)
