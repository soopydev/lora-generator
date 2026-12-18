"""Project data model. Everything a project knows lives in project.json."""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Discriminator, Field, field_validator, model_validator
from pydantic import Tag as Variant  # Tag below names a booru tag

from .backends import MOSS
from .concept_vocab import (DEFAULT_SUBJECT_POOL, GENDER_NOUN, GENDERED_DIMS, MAX_PEOPLE, MAX_POV_PEOPLE, VIEWS,
                            concept_panel_keys)
from .llm_prompts import PROPOSE_BELOW, UNSURE_BELOW
from .vocab import DEFAULT_ALT_OUTFITS, DEFAULT_ALT_STYLES, PANEL_KEYS


class Stage(StrEnum):
    NEW = "new"
    BIBLE = "bible"
    SHEET = "sheet"
    SHOTLIST = "shotlist"
    REVIEW = "review"
    CAPTIONS = "captions"
    DONE = "done"


class TagCategory(StrEnum):
    IDENTITY = "identity"
    OUTFIT = "outfit"
    STYLE = "style"
    OTHER = "other"


class _Model(BaseModel):
    """Base for every persisted model: invalid assignments fail now, not on the next load."""

    model_config = ConfigDict(validate_assignment=True)


class Tag(_Model):
    name: str
    category: TagCategory = TagCategory.OTHER


class CharacterBible(_Model):
    kind: Literal["character"] = "character"
    trigger: str = ""
    subject: str = "1girl"
    tags: list[Tag] = Field(default_factory=list)
    description: str = ""  # appearance sentence from the VLM, user-editable
    outfit: str = ""
    style: str = ""

    def tags_in(self, category: TagCategory) -> list[str]:
        return [t.name for t in self.tags if t.category == category]


class CastSlot(_Model):
    """One person of an interaction: what they do, and optionally a chargen character in their place."""
    role: str = ""                 # e.g. "carries the other on their back"; "" = does what everyone does
    character: str | None = None   # a character project's name; None = always a person from the pool
    share: int = Field(100, ge=0, le=100)  # % of shots where the character fills this slot
    gender: str = ""               # a pool person's gender (1girl / 1boy); "" = drawn from the pool, like "Who"
    # A snapshot of the character, taken when the bible is saved (captions never load another project):
    trigger: str = ""
    subject: str = "1girl"
    identity: list[str] = Field(default_factory=list)  # its identity tags: pruned from captions with it in them
    design_image: str = ""  # Project.design_image: kept when the character is deleted

    @field_validator("role")
    @classmethod
    def _clean_role(cls, role: str) -> str:
        """Prompts and captions put the role after "one person": "Carries the other." -> "carries the other"."""
        role = " ".join(role.split()).rstrip(".")
        return role[:1].lower() + role[1:] if role[1:2].islower() else role

    @field_validator("identity")
    @classmethod
    def _clean_identity(cls, tags: list[str]) -> list[str]:
        return _booru(tags)

    @field_validator("gender")
    @classmethod
    def _known_gender(cls, gender: str) -> str:
        if gender and gender not in GENDER_NOUN:
            raise ValueError(f"a slot's gender is one of {', '.join(GENDER_NOUN)}, or empty for any")
        return gender

    @model_validator(mode="after")
    def _character_has_a_trigger(self):
        if self.character and not self.trigger.strip():  # its captions would prune its look with nothing in its place
            raise ValueError(f"cast character {self.character!r} has no trigger")
        return self


def _booru(tags: list[str]) -> list[str]:
    """Tags as the tagger writes them (lowercase, spaces, single-spaced), so they compare with its output."""
    return [t for t in (" ".join(x.replace("_", " ").lower().split()) for x in tags) if t]


class ConceptBible(_Model):
    """An outfit or an action that many different generic people wear / perform."""
    kind: Literal["concept"] = "concept"
    concept_type: Literal["outfit", "action"] = "outfit"
    trigger: str = ""
    description: str = ""  # what the concept is (VLM, user-editable)
    people: int = Field(1, ge=1, le=MAX_PEOPLE)  # how many people the concept involves
    tags: list[str] = Field(default_factory=list)       # the concept's own tags: absorbed by the trigger
    seen_tags: list[str] = Field(default_factory=list)  # other tags the tagger saw on the references
    setting: str = ""  # e.g. "at a bar counter": shots vary its lighting instead of random backgrounds
    genders: Literal["women", "men", "both"] = "both"  # who the dataset shows; outfits: one mannequin set per sex
    style: str = ""
    slots: list[CastSlot] = Field(default_factory=list)  # interactions; may be shorter than people (old projects)
    views: list[str] = Field(default_factory=list)       # per reference, the view it shows (VIEWS): actions, and outfits with the mannequins off
    camera: Literal["scene", "pov"] = "scene"  # actions: "pov" = the camera is the viewer's eyes
    viewer: CastSlot = Field(default_factory=CastSlot)  # POV: what the viewer does, their gender; never a character
    viewer_body: list[bool] = Field(default_factory=list)  # POV, per reference: the viewer's hands / legs show
    # False: no mannequin sheet; each reference is a view panel and the shots copy the references (design 2026-12-08)
    mannequins: bool = True
    # mannequins on, view panels only: drawn under the Qwen-Image-2.1 Fun ControlNet with the reference's depth map
    depth_panels: bool = False
    depth_strength: float = Field(0.6, ge=0.0, le=1.0)

    @field_validator("views")
    @classmethod
    def _known_views(cls, views: list[str]) -> list[str]:
        if bad := [v for v in views if v not in VIEWS]:
            raise ValueError(f"unknown view {bad[0]!r}: use one of {', '.join(VIEWS)}")
        return views

    @model_validator(mode="after")
    def _one_slot_per_character(self):
        names = [s.character for s in self.slots if s.character]
        if len(names) != len(set(names)):
            raise ValueError("a character can fill only one slot")
        return self

    @model_validator(mode="after")
    def _pov(self):
        # NB a rejected assignment is not rolled back (pydantic 2): callers raise, and store.update drops the project
        # (never catch the ValidationError and save; set camera "scene" first, then people, then the camera)
        if self.camera == "pov" and self.concept_type != "action":
            raise ValueError("only an action can be seen through the viewer's eyes")
        if self.camera == "pov" and self.people > MAX_POV_PEOPLE:
            raise ValueError(f"a POV action shows at most {MAX_POV_PEOPLE} people on screen, besides the viewer")
        if self.viewer.character:  # only hands and sleeves would show: a character's look cannot come through
            raise ValueError("the viewer cannot be a character")
        return self

    @model_validator(mode="after")
    def _depth_needs_mannequins(self):
        if self.depth_panels and not self.mannequins:
            raise ValueError("depth-guided panels need the mannequin sheet")
        return self

    def cast_slots(self) -> list[CastSlot]:
        """Exactly `people` slots: missing ones are blank pool slots."""
        return [*self.slots, *(CastSlot() for _ in range(self.people - len(self.slots)))][: self.people]


def _bible_kind(value) -> str:
    kind = value.get("kind") if isinstance(value, dict) else getattr(value, "kind", None)
    return kind or "character"  # project.json files from before concept projects have no kind


Bible = Annotated[
    Union[Annotated[CharacterBible, Variant("character")], Annotated[ConceptBible, Variant("concept")]],
    Discriminator(_bible_kind),
]


class Person(_Model):
    """One generic person in a concept shot, drawn from RunOptions.subject_pool."""
    gender: str = "1girl"
    age: str = ""
    body: str = ""
    skin: str = ""
    hair_color: str = ""
    hair_style: str = ""
    outfit: str = ""  # action concepts only: outfit concepts dress everyone in the concept
    role: str = ""                # interactions: the slot's role when the shot was dealt
    take: int = 0                 # interactions: bumped to render this person's portrait again
    character: str | None = None  # a chargen character playing this person (interactions); no pool traits then
    trigger: str = ""             # the character's, copied from its CastSlot
    identity: list[str] = Field(default_factory=list)

    @field_validator("identity")
    @classmethod
    def _clean_identity(cls, tags: list[str]) -> list[str]:
        return _booru(tags)

    def is_character(self) -> bool:
        return self.character is not None

    def traits(self) -> list[str]:
        """The tags this person was planned with: captions keep them even when a cast character shares them."""
        return [t.strip() for x in (self.body, self.skin, self.hair_color, self.hair_style, self.outfit)
                for t in x.split(",") if t.strip()]

    def describe(self) -> str:
        lead = " ".join(x for x in (self.age, GENDER_NOUN.get(self.gender, "person")) if x)
        traits = ", ".join(x for x in (self.body, self.skin, self.hair_color, self.hair_style) if x)
        article = "an" if lead[:1] in tuple("aeiou") else "a"
        return f"{article} {lead}" + (f" ({traits})" if traits else "")


class DatasetTarget(_Model):
    """When a dataset is big and varied enough to train (dataset.py). None = the project kind's default."""
    min_images: int | None = Field(None, ge=1, le=500)
    rules: dict[str, int] | None = None  # dataset.FEATURES name -> approved images that must show it
    train_when_full: bool = False

    @field_validator("rules")
    @classmethod
    def _known_features(cls, rules: dict[str, int] | None) -> dict[str, int] | None:
        from .dataset import FEATURES  # local: dataset imports this module
        if rules is not None:
            if bad := [k for k in rules if k not in FEATURES]:
                raise ValueError(f"unknown coverage rule {bad[0]!r}: use one of {', '.join(FEATURES)}")
            if any(not 0 <= v <= 500 for v in rules.values()):
                raise ValueError("a coverage rule needs 0-500 images")
        return rules


class RunOptions(_Model):
    outfit_mode: Literal["fixed", "varied"] = "fixed"
    style_mode: Literal["locked", "varied"] = "locked"
    shot_count: int = Field(40, ge=1, le=100)
    candidates_per_shot: int = Field(2, ge=1, le=4)
    panel_candidates: int = Field(3, ge=1, le=4)
    seed: int = 0
    alt_outfit_share: float = Field(0.35, ge=0, le=1)
    alt_style_share: float = Field(0.30, ge=0, le=1)
    alt_outfits: list[str] = Field(default_factory=lambda: list(DEFAULT_ALT_OUTFITS))
    alt_styles: list[str] = Field(default_factory=lambda: list(DEFAULT_ALT_STYLES))
    include_sheet: bool = True
    sheet_cap: int = Field(4, ge=0, le=6)
    caption_format: Literal["multi", "tags", "nl", "single"] = "multi"
    num_repeats: int = Field(10, ge=1, le=100)
    reg_images: bool = False  # train with regularization images (regularize.py); concepts default to True
    target: DatasetTarget = Field(default_factory=DatasetTarget)  # the Dataset page's meter (design 2026-12-09)
    subject_pool: dict[str, list[str]] = Field(  # concept projects: who wears / performs the concept
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_SUBJECT_POOL.items()})

    @field_validator("subject_pool")
    @classmethod
    def _clean_pool(cls, pool: dict[str, list[str]]) -> dict[str, list[str]]:
        """Values become booru-style (lowercase, single spaces): captions and checks compare them with tagger tags.
        Genders must be ones the prompts and caption counts know."""
        pool = {dim: [" ".join(v.lower().split()) for v in values if v.strip()] for dim, values in pool.items()}
        if bad := [g for g in pool.get("gender", []) if g not in GENDER_NOUN]:
            raise ValueError(f"unknown gender {bad[0]!r}: use one of {', '.join(GENDER_NOUN)}")
        for key in pool:
            dim, sep, gender = key.partition(":")
            if sep and (dim not in GENDERED_DIMS or gender not in GENDER_NOUN):
                raise ValueError(f"unknown pool list {key!r}: per-gender lists are "
                                 f"{', '.join(GENDERED_DIMS)} followed by :{' or :'.join(GENDER_NOUN)}")
        return pool


class TagChange(_Model):
    """One correction of the tagger (corrections.py): tag is missing, is wrong, or should be called `to`."""
    op: Literal["add", "remove", "rename"]
    tag: str
    to: str = ""

    @model_validator(mode="before")
    @classmethod
    def _one_tag(cls, data):
        """Tags as the tagger writes them, exactly one each."""
        from .tags import split_tags  # local: tags imports this module
        if not isinstance(data, dict):
            return data
        tag, to = split_tags(str(data.get("tag") or "")), split_tags(str(data.get("to") or ""))
        if len(tag) != 1:
            raise ValueError("enter exactly one tag")
        if data.get("op") == "rename":
            if len(to) != 1:
                raise ValueError("enter exactly one new name for the tag")
            if to == tag:
                raise ValueError("the new name is the old one")
        return {**data, "tag": tag[0], "to": to[0] if data.get("op") == "rename" else ""}

    def label(self) -> str:
        return {"add": f"add {self.tag}", "remove": f"remove {self.tag}", "rename": f"{self.tag} → {self.to}"}[self.op]


class Candidate(_Model):
    id: str
    seed: int
    status: Literal["queued", "done", "failed"] = "queued"
    path: str | None = None  # relative to the project directory
    job_id: str | None = None
    error: str | None = None
    tags: list[str] = Field(default_factory=list)  # WD tagger reading of the finished image, corrected
    read: list[str] = Field(default_factory=list)  # the tagger's own reading where the corrected one differs
    opinions: dict[str, bool | None] = Field(default_factory=dict)  # tag -> whether the AI sees it (vision.doubts)
    fixes: list[TagChange] = Field(default_factory=list)  # accepted corrections of this image (corrections.py)
    portraits: list[str] = Field(default_factory=list)  # interaction shots: the portrait files it was made from


class _HasCandidates(_Model):
    candidates: list[Candidate] = Field(default_factory=list)
    approved: str | None = None

    def candidate(self, cid: str) -> Candidate | None:
        return next((c for c in self.candidates if c.id == cid), None)

    def approved_path(self) -> str | None:
        c = self.candidate(self.approved) if self.approved else None
        return c.path if c is not None and c.status == "done" else None

    def busy(self) -> bool:
        return any(c.status == "queued" for c in self.candidates)


class Panel(_HasCandidates):
    key: str
    notes: str = ""
    prompt_override: str | None = None


class Shot(_HasCandidates):
    id: str
    framing: str
    angle: str
    pose: str
    expression: str
    background: str
    outfit: str | None = None  # None = default outfit, else alternate outfit tags
    style: str | None = None   # None = source style, else a style tag
    cast: list[Person] = Field(default_factory=list)  # concept projects: the people in the shot
    viewer: Person | None = None  # POV concepts: the viewer, drawn only as hands and sleeves
    panel: str | None = None   # set when this dataset item is an approved sheet panel
    imported: bool = False  # an image the user imported: approved as it is, never rendered (design 2026-12-09)
    digest: str = ""  # imported: the hash of its pixels (store._pixels): a copy uploaded again is skipped
    checkpoint: str = ""  # a translated LoRA's shot: the checkpoint it was planned for (design 2026-12-13)
    prompt_override: str | None = None
    rejected: bool = False
    tagger_tags: list[str] = Field(default_factory=list)  # the caption pass's reading, corrected
    tagger_read: list[str] = Field(default_factory=list)  # the tagger's own where it differs
    tags_caption: str = ""
    nl_caption: str = ""
    caption_error: str | None = None
    caption_queued: bool = False  # a caption job is pending: edits would be overwritten by it


class Answer(_Model):
    """One image a correction asks about: is the thing clearly visible there?"""
    shot: str
    candidate: str
    path: str = ""  # the picture that was asked about: a sheet item keeps its candidate's id with a new panel
    done: bool = False
    seen: bool | None = None  # None although done: no usable answer


class Correction(_Model):
    """A change the user asked the AI about (the Corrections page); gone once it is applied or dismissed."""
    id: str
    change: TagChange
    look: str = ""  # what to look for, in the user's words
    items: list[Answer] = Field(default_factory=list)
    queued: bool = False
    error: str | None = None

    def proposed(self, a: Answer) -> bool:
        """The answer speaks for the change: a wrong tag is one whose thing is not there."""
        return a.seen is (self.change.op != "remove")


class FitAnswer(_Model):
    """What the AI says about one value of the plan (plan_check.py)."""
    axis: str
    value: str
    done: bool = False
    sure: float | None = None  # how sure it is that the value suits, 0 to 1; None although done: no usable answer
    decided: bool = False  # settings were applied since: the answer no longer moves the switch

    def verdict(self) -> Literal["open", "none", "ok", "unsure", "no"]:
        if not self.done:
            return "open"
        if self.sure is None:
            return "none"
        return "no" if self.sure < PROPOSE_BELOW else "unsure" if self.sure < UNSURE_BELOW else "ok"


class PlanFit(_Model):
    """Which values of the shot plan suit this LoRA (plan_fit.py), and the AI's last check of them (plan_check.py)."""
    values: dict[str, dict[str, Literal["rarely", "never"]]] = Field(default_factory=dict)  # axis ("outfit": the
    # alternative outfits) -> value; what is not listed is planned normally
    answers: list[FitAnswer] = Field(default_factory=list)
    teaches: str = ""      # what the AI was asked about, in the user's words
    about: str = ""        # the bible it was asked about (plan_check.fingerprint)
    queued: bool = False
    error: str | None = None

    def factor(self, axis: str, value: str) -> float:
        """How often it is planned: 1, or 0.25 (rarely), or 0 (never)."""
        return {"rarely": 0.25, "never": 0.0}.get(self.values.get(axis, {}).get(value), 1)


class TrainRun(_Model):
    """The last training started from the UI. The process itself lives in training's registry."""
    id: str = ""  # per queued training: its worker job carries it
    status: Literal["idle", "queued", "running", "done", "failed", "cancelled"] = "idle"
    epochs: int = Field(10, ge=1, le=100)
    dim: int = Field(32, ge=1, le=256)
    lr: float = Field(2e-5, gt=0, le=1)
    reg: bool = False  # with regularization images
    model: str = ""  # base model (decides the backend); "" = the Test grid's, as before backends
    save_every: int = Field(2, ge=1, le=100)  # the backend's: every 2 epochs (Anima), every epoch (MOSS)
    reg_done: int = 0  # rendered so far (before the training steps start)
    reg_total: int = 0
    step: int = 0
    total: int = 0
    epoch: int = 0
    error: str | None = None

    def active(self) -> bool:
        return self.status in ("queued", "running")


class GridCell(Candidate):
    """One test image: prompt row x epoch column, rendered with the settings recorded here."""
    prompt: int
    epoch: str      # "000004" | "final"
    run_id: str     # lora/run.json of the training that produced the LoRA
    text: str       # the prompt as rendered
    negative: str = ""
    model: str
    strength: float

    def matches(self, grid: "LoraGrid", run_id: str | None) -> bool:
        """Rendered (or queued) with the grid's current settings for its row: the one rule for "current", used by
        Pipeline.queue_test_grid and by the page that dims stale cells."""
        row = self.prompt
        return (row < len(grid.prompts) and self.text == grid.prompts[row] and self.seed == grid.row_seed(row)
                and self.negative == grid.negative and self.model == grid.model and self.strength == grid.strength
                and self.run_id == run_id)


class ProbeCell(Candidate):
    """One probe image of an old LoRA: checkpoint x strength, same prompt and seed (design 2026-12-13)."""
    checkpoint: str
    strength: float  # 0 = without the LoRA
    text: str
    negative: str = ""


class SourceLora(_Model):
    """The old LoRA a translated project is drawn with (design 2026-12-13)."""
    file: str  # as ComfyUI lists it
    arch: Literal["sdxl"] = "sdxl"  # which graph renders it; SD1.5 would be a second one
    trigger: str = ""  # the old LoRA's own trigger, verbatim (SDXL's tokenizer keeps underscores apart)
    extra: list[str] = Field(default_factory=list)  # in every prompt too, but never absorbed by the new trigger
    tags: dict[str, int] = Field(default_factory=dict)  # a snapshot of its training tags (source_lora.tag_counts)
    strength: float = Field(0.8, ge=0, le=2)
    checkpoints: list[str] = Field(default_factory=list)  # chosen on the probe page; the shots rotate over them
    readable: list[str] = Field(default_factory=list)  # core tags the tagger read on the probe: what verdicts check
    probe: list[ProbeCell] = Field(default_factory=list)
    probe_default: str = ""  # the prompt suggested when the probe was rendered: a text equal to it was not edited

    def cell(self, cid: str) -> ProbeCell | None:
        return next((c for c in self.probe if c.id == cid), None)


class LoraGrid(_Model):
    prompts: list[str] = Field(default_factory=list)  # empty = not suggested yet
    # the base model (its backend: backends.for_model) and that backend's default negative; new projects start on
    # MOSS-Image, saved ones keep theirs (project.json stores both)
    negative: str = MOSS.negative
    model: str = MOSS.default_model
    strength: float = Field(1.0, ge=0, le=2)
    seed: int = Field(0, ge=0)
    cells: list[GridCell] = Field(default_factory=list)
    originals: list[GridCell] = Field(default_factory=list)  # translated projects: the old LoRA's image per row,
    # with the checkpoint, strength and prompt it was rendered with (they do not follow the grid's settings)

    def cell(self, cid: str) -> GridCell | None:
        return next((c for c in [*self.cells, *self.originals] if c.id == cid), None)

    def row_seed(self, row: int) -> int:
        """One seed per row, shared by every epoch: the columns differ only by the LoRA."""
        return (self.seed + row) % 2**32


class ChosenLora(_Model):
    """The epoch the Test page marked "use this epoch": what scenes (and later the LoRA library) use. It stays when
    the project trains again; Pipeline.chosen_lora then reports it as from an older training (its files are gone)."""
    run_id: str
    epoch: str = Field(pattern=r"^(\d{6}|final)$")  # Epoch.key: "000004" | "final"
    backend: str  # backends key of the training
    model: str  # the base model it was trained on ("" for a run from before backends)
    strength: float = Field(1.0, ge=0, le=2)
    trigger: str  # the one the LoRA was trained with (run.json), not the bible's if it changed since
    rating: str = ""  # the rating and epochs of that training; "" / None: trained before run.json had them
    epochs: int | None = None


class CivitaiFields(_Model):
    """The fields of Civitai's upload form (design 2026-12-14)."""
    name: str = Field(min_length=1, max_length=100)
    version: str = Field(min_length=1, max_length=100)
    tags: list[str] = Field(default_factory=list)  # the first is Civitai's category
    trigger_words: list[str] = Field(default_factory=list)
    description: str = ""  # plain text: a blank line starts a paragraph, "- " a list item
    strength: float = Field(1.0, ge=0, le=2)
    min_strength: float | None = Field(None, ge=0, le=2)  # None: left empty on Civitai
    max_strength: float | None = Field(None, ge=0, le=2)
    epochs: int | None = Field(None, ge=0, le=100_000)
    steps: int | None = Field(None, ge=0)
    notes: str = ""  # "Version changes or notes", written like the description
    mature: bool = False

    @model_validator(mode="after")
    def _range(self):
        low = self.strength if self.min_strength is None else self.min_strength
        high = self.strength if self.max_strength is None else self.max_strength
        if not low <= self.strength <= high:
            raise ValueError("the recommended strength must lie between the lowest and the highest")
        return self


class CivitaiUpload(_Model):
    """The draft on Civitai, step by step: a step whose id is here is never repeated."""
    status: Literal["idle", "queued", "running", "done", "failed", "cancelled"] = "idle"
    error: str | None = None
    host: str = ""  # civitai.com or civitai.red (civitai.upload_host)
    lora: str = ""  # the training and epoch it was made for (civitai.lora_id)
    model_id: int | None = None
    version_id: int | None = None
    file_sent: bool = False
    post_id: int | None = None
    added: bool = False  # a version added to an earlier upload's model
    file_url: str = ""  # the LoRA in Civitai's storage, until it is registered
    file_backend: str | None = None
    pending: str = ""  # "model", "version", "file" or "images" was asked for and no answer saved: it may exist
    previous: CivitaiUpload | None = None  # the upload this one replaces, until it has created something itself

    def active(self) -> bool:
        return self.status in ("queued", "running")


class CivitaiState(_Model):
    fields: CivitaiFields | None = None  # None: the page shows suggestions (untouched ones are not saved: they
    # would stay when the LoRA is trained again)
    images: list[str] | None = None  # showcase images (grid cell ids); None: the default choice
    saved_for: str = ""  # the training and epoch the fields were saved for (civitai.lora_id)
    prepared: str = ""  # what civitai/ was made from (civitai.fingerprint)
    upload: CivitaiUpload = Field(default_factory=CivitaiUpload)


def _genders_from_pool(data: dict) -> dict:
    """A concept saved before the gender option: derive it from the gender pool it had, or the next save of the
    bible form would turn a women-only pool into women and men (review 2026-12-04)."""
    bible = data.get("bible")
    if not (isinstance(bible, dict) and bible.get("kind") == "concept" and "genders" not in bible):
        return data
    options = data.get("options")
    pool = options.get("subject_pool", {}) if isinstance(options, dict) else {}
    genders = set(pool.get("gender") or ["1girl", "1boy"])
    value = {frozenset({"1girl"}): "women", frozenset({"1boy"}): "men"}.get(frozenset(genders), "both")
    return {**data, "bible": {**bible, "genders": value}}


Rating = Literal["safe", "sensitive", "nsfw", "explicit"]  # Anima's rating tags (rating.py)


class Project(_Model):
    name: str
    stage: Stage = Stage.NEW
    input_image: str = ""  # relative path, e.g. "input/source.png"
    input_images: list[str] = Field(default_factory=list)  # concept projects: the 1-5 references
    input_sizes: list[tuple[int, int] | None] = Field(default_factory=list)  # concept references (w, h); None:
    # unreadable at upload
    analyze_error: str | None = None
    bible: Bible = Field(default_factory=CharacterBible)
    options: RunOptions = Field(default_factory=RunOptions)
    panels: list[Panel] = Field(default_factory=lambda: [Panel(key=k) for k in PANEL_KEYS])
    shots: list[Shot] = Field(default_factory=list)
    training: TrainRun = Field(default_factory=TrainRun)
    grid: LoraGrid = Field(default_factory=LoraGrid)
    lora: ChosenLora | None = None  # the epoch chosen for use (Test page)
    civitai: CivitaiState = Field(default_factory=CivitaiState)
    rating: Rating = "safe"  # captions and Anima prompts carry it; nsfw/explicit are adults-only (rating.py)
    # import: a dataset of existing images; lora: drawn by an old LoRA (source_lora)
    source: Literal["illustration", "import", "lora"] = "illustration"
    source_lora: SourceLora | None = None
    design: str | None = None  # the character design it was made from (designer.py); it may be gone
    design_image: str = ""  # why that design's image may not be used in an adults-only project
    topup_rounds: int = 0      # top-ups since the meter was last full (dataset.MAX_ROUNDS)
    full_fired: bool = False   # "train when full" fired for this fill; re-armed when the meter drops
    dataset_error: str | None = None  # the last Train / train-when-full failure, shown on the Dataset page
    dataset_queued: bool = False  # a finish_dataset job is queued or running: a second Train is refused
    import_count: int = 0  # the highest imported item number ever given: ids are never reused (a removed i007's
    # id would otherwise name a new image while a tagger job still holds the old one's reading)
    import_skipped: list[str] = Field(default_factory=list)  # the last upload's skipped files, "file: reason"
    corrections: list[Correction] = Field(default_factory=list)  # open ones (the Corrections page)
    rules: list[TagChange] = Field(default_factory=list)  # applied to every tagger reading (corrections.py)
    plan_fit: PlanFit = Field(default_factory=PlanFit)

    @field_validator("rules")
    @classmethod
    def _rules_do_not_add(cls, rules: list[TagChange]) -> list[TagChange]:
        if any(r.op == "add" for r in rules):
            raise ValueError("a rule ignores or renames a tag: one that is in every image belongs to the core tags")
        return rules

    @model_validator(mode="before")
    @classmethod
    def _default_panels(cls, data):
        """A concept project without a panel list gets its concept's panels, not the character sheet's."""
        if isinstance(data, dict):
            data = _genders_from_pool(data)
        if isinstance(data, dict) and "panels" not in data:
            bible = data.get("bible")
            bible = bible.model_dump() if isinstance(bible, BaseModel) else bible
            if isinstance(bible, dict) and bible.get("kind") == "concept":
                keys = concept_panel_keys(bible.get("concept_type", "outfit"), bible.get("genders", "both"),
                                          bible.get("people", 1), len(data.get("input_images") or [""]),
                                          bible.get("camera", "scene"), mannequins=bible.get("mannequins", True))
                data = {**data, "panels": [Panel(key=k) for k in keys]}
        return data

    @property
    def kind(self) -> str:
        return self.bible.kind

    @property
    def plans_by_topup(self) -> bool:
        """No shot list: the Dataset page's top-ups plan the shots (imports and translated LoRAs)."""
        return self.source != "illustration"

    def inputs(self) -> list[str]:
        """The uploaded source images, in order (reference roles with a source index point into this list)."""
        return self.input_images or [self.input_image]

    def panel(self, key: str) -> Panel:
        for p in self.panels:
            if p.key == key:
                return p
        raise KeyError(f"unknown panel {key!r}")

    def shot(self, shot_id: str) -> Shot:
        for s in self.shots:
            if s.id == shot_id:
                return s
        raise KeyError(f"unknown shot {shot_id!r}")

    def correction(self, cid: str) -> Correction:
        for c in self.corrections:
            if c.id == cid:
                return c
        raise KeyError(f"unknown correction {cid!r}")

    def busy(self) -> bool:
        return any(x.busy() for x in [*self.panels, *self.shots])

    @model_validator(mode="after")
    def _lora_source(self):
        if (self.source == "lora") != (self.source_lora is not None):
            raise ValueError("a translated project (and only that) has a source LoRA")
        return self
