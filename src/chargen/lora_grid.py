"""LoRA test grid: suggested prompts, saved epochs, linking LoRAs into ComfyUI, the test workflow."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .captions import normalize_trigger
from .concept_vocab import POV_BODY_TAGS
from .export import dataset_items
from .models import Project
from .rating import quality
from .tags import add_count, split_tags
from .vocab import AXES, DEFAULT_ALT_OUTFITS, DEFAULT_ALT_STYLES
from .workflow import patched, set_input

QUALITY = quality("safe")  # portraits (always safe); Test-grid rows use quality(project.rating)
GRID_SIZE = (832, 1216)


# ---------- suggested prompts ----------
def _tags(*parts: str) -> list[str]:
    return [t for part in parts for t in split_tags(part)]


def _least_used(project: Project, axis: str, exclude: set[str]) -> str:
    used = Counter(getattr(s, axis) for s in dataset_items(project))
    keys = [k for k in AXES[axis] if k not in exclude]
    return min(keys, key=lambda k: (used[k], keys.index(k)))


def _untrained(defaults: list[str], trained: list[str]) -> str:
    return next((o for o in defaults if o not in trained), defaults[0])


def suggest_prompts(project: Project) -> list[str]:
    """Six prompts: baseline, unseen pose/place, upper body at night, outfit swap, style swap, and a bleed check
    (the unseen prompt without the trigger: it must not look like the character)."""
    b, o = project.bible, project.options
    trigger = normalize_trigger(b.trigger)
    # the trigger goes in verbatim, exactly as build_tag_caption writes it (tag normalising would turn _ into a space)
    head = [*_tags(quality(project.rating), b.subject or "1girl"), "solo", *([trigger] if trigger else [])]
    join = lambda *parts: ", ".join(dict.fromkeys([*head, *_tags(*parts)]))
    pose = AXES["pose"][_least_used(project, "pose", {"standing"})].tag
    expression = AXES["expression"][_least_used(project, "expression", {"neutral"})].tag
    background = AXES["background"][_least_used(project, "background", {"white", "color"})].tag
    outfit = _untrained(DEFAULT_ALT_OUTFITS, o.alt_outfits if o.outfit_mode == "varied" else [])
    style = _untrained(DEFAULT_ALT_STYLES, o.alt_styles if o.style_mode == "varied" else [])
    unseen = ["full body", pose, expression, background]
    return [
        join("standing, full body, simple background, white background, looking at viewer"),
        join(*unseen),
        join("upper body, smile, outdoors, night, city lights"),
        join(outfit, "cowboy shot, standing, outdoors, park, tree, day"),
        join(style, "upper body, simple background"),
        ", ".join(t for t in dict.fromkeys([*head, *_tags(*unseen)]) if t != trigger),
    ]


# ---------- run info and saved epochs ----------
@dataclass(frozen=True)
class Epoch:
    key: str     # "000004" | "final"
    label: str
    raw: Path    # sd-scripts format (may be gone when only the converted file is left)
    comfy: Path  # <raw stem>_comfy.safetensors (converted on demand)


_STEM = re.compile(r"(.+?)(?:-\d{6})?(?:_comfy)?")


def write_run(lora_dir: Path, run: dict) -> None:
    """Atomic: the page and the worker read run.json at any time."""
    tmp = lora_dir / "run.json.tmp"
    tmp.write_text(json.dumps(run), encoding="utf-8")
    os.replace(tmp, lora_dir / "run.json")


def read_run(lora_dir: Path, default_name: str) -> dict | None:
    """lora/run.json: which training produced the files ({"run_id", "name", "backend", "model"}). Training writes
    it when it starts; runs from before backends (no "backend") were all Anima.
    LoRAs trained before that file existed (or with an unreadable one) get a run derived from the files: the name
    from their file names (default_name wins if several fit), the id from their timestamps, so it stays the same
    even if it cannot be saved. None when there is no LoRA at all."""
    try:
        run = json.loads((lora_dir / "run.json").read_text(encoding="utf-8"))
        if isinstance(run, dict) and all(isinstance(run.get(k), str) and run[k] for k in ("run_id", "name")):
            run = {"backend": "anima", "model": "", **run}
            # not a string (a hand-edited file): kept as an unknown backend the grid refuses
            return run | {k: str(run[k]) for k in ("backend", "model") if not isinstance(run[k], str)}
    except (OSError, ValueError):
        pass
    files = sorted(lora_dir.glob("*.safetensors")) if lora_dir.is_dir() else []
    names = {_STEM.fullmatch(f.stem).group(1) for f in files}
    name = default_name if default_name in names else (names.pop() if len(names) == 1 else None)
    if name is None:
        return None
    stamp = min(f.stat().st_mtime for f in files)
    run = {"run_id": "legacy-" + time.strftime("%Y%m%d-%H%M%S", time.localtime(stamp)), "name": name,
           "backend": "anima", "model": ""}
    try:
        write_run(lora_dir, run)
    except OSError:
        pass  # the derived run is stable anyway
    return run


def epoch_label(key: str) -> str:
    """ "000004" -> "epoch 4", "final" -> "final"."""
    return "final" if key == "final" else f"epoch {int(key)}" if key.isdigit() else key


def find_epochs(lora_dir: Path, name: str, converts: bool = True) -> list[Epoch]:
    """The saved epochs of LoRA <name>: <name>-000002.safetensors ... and the final <name>.safetensors. With
    converts=False (MOSS) ComfyUI loads the sd-scripts file itself: comfy is raw."""
    pattern = re.compile(rf"{re.escape(name)}(?:-(\d{{6}}))?(?:_comfy)?\.safetensors")
    keys = {m.group(1) or "final" for f in lora_dir.glob("*.safetensors") if (m := pattern.fullmatch(f.name))}
    out = []
    for key in sorted(keys, key=lambda k: (k == "final", k)):
        stem = name if key == "final" else f"{name}-{key}"
        out.append(Epoch(key, epoch_label(key),
                         lora_dir / f"{stem}.safetensors",
                         lora_dir / (f"{stem}_comfy.safetensors" if converts else f"{stem}.safetensors")))
    return out


# ---------- linking into ComfyUI ----------
def pick_root(src: Path, roots: list[str]) -> Path:
    """The first ComfyUI loras folder on the same drive as src (hardlinks work there), else the first one."""
    if not roots:
        raise ValueError("ComfyUI reports no loras folder")
    drive = lambda path: os.path.splitdrive(str(Path(path).resolve()))[0].lower()  # resolve: mapped / subst drives
    return Path(next((r for r in roots if drive(r) == drive(src)), roots[0]))


def _same_file(a: Path, b: Path) -> bool:
    try:
        if os.path.samefile(a, b):
            return True
        sa, sb = a.stat(), b.stat()  # a copy: copy2 keeps the modification time
        return (sa.st_size, sa.st_mtime_ns) == (sb.st_size, sb.st_mtime_ns)
    except OSError:
        return False


def link_lora(src: Path, roots: list[str], project: str, run_id: str) -> str:
    """Make src visible to ComfyUI as chargen/<project>/<run_id>/<file> and return that name (ComfyUI lists LoRAs
    relative to their root, with os.sep). A new run id gives new names, so ComfyUI's output cache cannot return an
    image rendered with an older training. Older run folders of the project are removed."""
    root = pick_root(src, roots)
    base = root / "chargen" / project
    dest = base / run_id / src.name
    if not _same_file(src, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.unlink(missing_ok=True)
        try:
            os.link(src, dest)
        except OSError:  # another drive, or a file system without hardlinks
            shutil.copy2(src, dest)
    for old in base.iterdir():
        if old.name != run_id:
            shutil.rmtree(old, ignore_errors=True)  # ComfyUI may still hold a file open: best effort
    return os.path.join("chargen", project, run_id, src.name)



def unlink_project_loras(roots: list[str], project: str) -> None:
    """Remove the project's chargen/<project>/ links from every ComfyUI loras folder (a deleted project). Best effort:
    ComfyUI may hold a file open."""
    for root in roots:
        shutil.rmtree(Path(root) / "chargen" / project, ignore_errors=True)

# ---------- workflow ----------
def grid_workflow(template: dict, model: str, lora: str, strength: float, prompt: str, negative: str,
                  seed: int, size: tuple[int, int] = GRID_SIZE) -> dict:
    """test.json filled in for one grid cell."""
    wf = patched(template)
    set_input(wf, "IN_MODEL", "unet_name", model)
    set_input(wf, "IN_LORA", "lora_name", lora)
    set_input(wf, "IN_LORA", "strength_model", strength)
    set_input(wf, "IN_PROMPT", "text", prompt)
    set_input(wf, "IN_NEGATIVE", "text", negative)
    set_input(wf, "IN_LATENT", "width", size[0])
    set_input(wf, "IN_LATENT", "height", size[1])
    set_input(wf, "IN_SEED", "seed", seed)
    return wf


_GROUP = {1: "1girl, solo", 2: "1boy, 1girl", 3: "2girls, 1boy"}
_UNUSUAL = {1: "1boy, solo, muscular, dark skin, short hair", 2: "2girls, long hair, short hair",
            3: "2boys, 1girl, tall, dark skin"}
def _viewer_gender(project: Project) -> str:
    """The viewer's gender as the captions count it: the slot's, else the one the project deals (one-gender
    projects), else the most common among the dealt viewers whose hands show; "" while there is none."""
    from .concept_prompts import viewer_shows
    from .concept_vocab import GENDERS
    b = project.bible
    if b.viewer.gender:
        return b.viewer.gender
    if len(GENDERS[b.genders]) == 1:
        return GENDERS[b.genders][0]
    seen = Counter(s.viewer.gender for s in project.shots if s.viewer and viewer_shows(project, s))
    return seen.most_common(1)[0][0] if seen else ""


def _pov_rows(project: Project, row, group: str, unusual: str, style: str) -> list[str]:
    """POV: every row says pov (the captions keep it outside the trigger), no framing (the dataset kept each
    reference's crop); the baseline without the trigger must not show the action."""
    b = project.bible
    shows = any(b.viewer_body) or (project.source_lora is not None
                                   and bool(POV_BODY_TAGS & set(project.source_lora.extra)))
    pov = "pov, pov hands" if shows else "pov"
    if shows:
        # the tagger counts the viewer's hands as a person, so the captions (and these prompts) do too
        gender = _viewer_gender(project)
        group, unusual = (", ".join(add_count(_tags(x), gender)) for x in (group, unusual))
    rows = [
        row(group, pov, "indoors"),
        row(unusual, pov, "outdoors, park, tree, day"),
        row(group, pov, "smile, night, city lights"),
        row(group, pov, style, "simple background"),  # the captions' order: trigger, pov, style
        row(group, pov, "indoors", with_trigger=False),
    ]
    if chars := [s for s in b.cast_slots() if s.character and s.trigger]:
        ct = normalize_trigger(chars[0].trigger)
        rows.append(row(group, ct, pov, "indoors"))
        rows.append(", ".join(dict.fromkeys([*_tags(quality(project.rating), chars[0].subject, "solo", ct),
                                             *_tags("standing, waving, outdoors, park, day")])))
    return rows


# concepts for one gender are tested on that gender only: the dataset never showed the other
_ONE_GENDER = {
    "women": {1: ("1girl, solo", "1girl, solo, muscular, dark skin, short hair"),
              2: ("2girls", "2girls, muscular, dark skin, short hair"),
              3: ("3girls", "3girls, tall, dark skin, short hair")},
    "men": {1: ("1boy, solo", "1boy, solo, plump, pale skin, long hair"),
            2: ("2boys", "2boys, plump, pale skin, long hair"),
            3: ("3boys", "3boys, tall, pale skin, long hair")},
}


def suggest_concept_prompts(project: Project) -> list[str]:
    """Five prompts: baseline, an unusual subject, upper body at night, a style swap, and the baseline without the
    trigger (it must not show the outfit / action); two more with a cast character."""
    b, o = project.bible, project.options
    trigger = normalize_trigger(b.trigger)
    n = b.people
    pose = "standing" if b.concept_type == "outfit" else ""
    style = _untrained(DEFAULT_ALT_STYLES, o.alt_styles if o.style_mode == "varied" else [])

    def row(who: str, *rest: str, with_trigger: bool = True) -> str:
        # the trigger goes in verbatim, exactly as the captions write it
        head = [*_tags(quality(project.rating), who), *([trigger] if with_trigger and trigger else [])]
        return ", ".join(dict.fromkeys([*head, *_tags(*rest)]))

    base = ("full body", pose, "simple background, white background")
    group, unusual = _GROUP[n], _UNUSUAL[n]
    if b.genders in _ONE_GENDER:
        group, unusual = _ONE_GENDER[b.genders][n]
    if b.camera == "pov":
        return _pov_rows(project, row, group, unusual, style)
    rows = [
        row(group, *base),
        row(unusual, "cowboy shot", pose, "outdoors, park, tree, day"),
        row(group, "upper body, smile, outdoors, night, city lights"),
        row(group, style, "upper body, simple background"),
        row(group, *base, with_trigger=False),
    ]
    # An interaction with a cast character: the character doing it, and the character doing something else without
    # the trigger (must not show the interaction). Row 1 (generic people) checks that the character does not take over.
    if chars := [s for s in b.cast_slots() if s.character and s.trigger]:
        ct = normalize_trigger(chars[0].trigger)
        rows.append(row(group, ct, *base))
        rows.append(", ".join(dict.fromkeys([*_tags(quality(project.rating), chars[0].subject, "solo", ct),
                                             *_tags("standing, waving, outdoors, park, day")])))
    return rows
