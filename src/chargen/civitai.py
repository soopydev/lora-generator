"""What a trained LoRA needs on civitai.com (design 2026-12-14): suggested form fields, showcase images and the files
to upload. Nothing here talks to Civitai (civitai_api.py does)."""
from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import shutil
import uuid
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .captions import has_trigger
from .lora_grid import epoch_label
from .models import CivitaiFields, CivitaiUpload, GridCell, Project
from .rating import ADULT_ONLY
from .store import _retry
from .tags import split_tags
from .workflow import WorkflowError, find_node

BASE_MODELS = {"anima": "Anima", "moss": "MOSS Image"}  # backend key -> Civitai's name for the base model
# Civitai's category tags for what chargen trains; a model may have only one of them
CATEGORIES = {"character": "character", "outfit": "clothing", "action": "action"}
# ComfyUI -> A1111 sampler names, which Civitai shows; others are written as they are
SAMPLERS = {"euler": "Euler", "euler_ancestral": "Euler a", "heun": "Heun", "dpm_2": "DPM2", "dpm_2_ancestral": "DPM2 a",
            "lms": "LMS", "dpmpp_2s_ancestral": "DPM++ 2S a", "dpmpp_sde": "DPM++ SDE", "dpmpp_2m": "DPM++ 2M",
            "dpmpp_2m_sde": "DPM++ 2M SDE", "dpmpp_3m_sde": "DPM++ 3M SDE", "ddim": "DDIM", "uni_pc": "UniPC"}


def base_model(backend: str) -> str:
    """Civitai's name for the base model of a backend; ValueError for one it has no name for here."""
    if backend not in BASE_MODELS:
        raise ValueError(f"no Civitai base model is known for the backend {backend!r}")
    return BASE_MODELS[backend]


# ---------- suggested fields ----------
def _title(name: str) -> str:
    """A project name as a title: "HoldingMoney" -> "Holding Money"."""
    return " ".join(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", re.sub(r"[_-]+", " ", name)).split()) or name


def _what(p: Project) -> str:
    return p.bible.concept_type if p.kind == "concept" else "character"


def _epochs(p: Project) -> int | None:
    """How many epochs the chosen file was trained for; None when the project does not say."""
    if p.lora.epoch.isdigit():
        return int(p.lora.epoch)
    if p.lora.epochs is not None:
        return p.lora.epochs
    return p.training.epochs if p.training.status == "done" else None


def _description(p: Project, info: dict) -> str:
    what, lora = _what(p), p.lora
    base = base_model(lora.backend)
    settings = [f"{label}: {info[key]:g}" if isinstance(info[key], (int, float)) else f"{label}: {info[key]}"
                for key, label in (("sampler", "Sampler"), ("steps", "Steps"), ("cfg", "CFG")) if key in info]
    return "\n".join([
        f"{_title(p.name)}: {'an' if what[0] in 'aeiou' else 'a'} {what} LoRA for {base}.", "",
        "How to use:", f"- Trigger: {lora.trigger}", f"- Strength: {lora.strength:g}", *(f"- {s}" for s in settings)])


def _notes(p: Project, epochs: int | None, trained: dict) -> str:
    """The version's notes: how it was trained. The user adds what changed."""
    model = f" ({_stem(p.lora.model)})" if p.lora.model else ""
    known = [(label, trained.get(key)) for label, key in (("Steps", "steps"), ("Rank", "dim"), ("Learning rate", "lr"),
                                                         ("Optimizer", "optimizer"), ("Resolution", "resolution"))]
    lines = [("Base model", base_model(p.lora.backend) + model), ("Epochs", epochs), *known]
    return "\n".join(["Training:", *(f"- {label}: {v:g}" if isinstance(v, float) else f"- {label}: {v}"
                                     for label, v in lines if v)])


def trained_info(lora: Path) -> dict:
    """{"epochs", "steps", "dim", "lr", "optimizer", "resolution"} as sd-scripts wrote them into the LoRA's header:
    how far this very file was trained. Without what it does not say."""
    try:
        with open(lora, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                return {}
            meta = json.loads(f.read(size)).get("__metadata__") or {}
        texts = {k: str(v) for k, v in meta.items()}
    except (OSError, ValueError, AttributeError):
        return {}
    out: dict = {}
    for key, name, kind in (("epochs", "ss_epoch", int), ("steps", "ss_steps", int), ("dim", "ss_network_dim", int),
                            ("lr", "ss_learning_rate", float)):
        try:
            value = kind(texts.get(name, ""))
        except ValueError:
            continue
        if math.isfinite(value) and value > 0:
            out[key] = value
    if m := re.match(r"[\w.]*?(\w+)(?:\(|$)", texts.get("ss_optimizer", "")):  # "torch.optim.AdamW(weight_decay=...)"
        if m.group(1) != "None":
            out["optimizer"] = m.group(1)
    if re.fullmatch(r"\d+x\d+", size := texts.get("modelspec.resolution", "")):
        out["resolution"] = size
    return out


def lora_id(p: Project) -> str:
    return f"{p.lora.run_id}/{p.lora.epoch}"


def _ratings(p: Project) -> set[str]:
    """The project's rating and what its LoRA was trained and tested as: lowering the rating afterwards does not
    change what is in the LoRA and its images. (Among other tags: look up the ratings wanted.)"""
    tags = {t for c in p.grid.cells if c.run_id == p.lora.run_id for t in split_tags(c.text)}
    return {p.rating, p.lora.rating} | tags


def adult_rating(p: Project) -> str | None:
    """nsfw or explicit when the project is, or its LoRA was trained or tested as that."""
    found = _ratings(p) & ADULT_ONLY
    return next((r for r in ("explicit", "nsfw") if r in found), None)


def upload_host(p: Project, fields: CivitaiFields) -> str:
    """The site this LoRA belongs on: civitai.red for sensitive and higher, else civitai.com."""
    return "civitai.red" if fields.mature or _ratings(p) & {"sensitive", *ADULT_ONLY} else "civitai.com"


def draft_url(u: CivitaiUpload) -> str | None:
    """Civitai's own page on which the user looks over the draft and publishes it."""
    if u.model_id is None:
        return None
    version = f"/model-versions/{u.version_id}" if u.added and u.version_id is not None else ""
    return f"https://{u.host}/models/{u.model_id}{version}/wizard"


def suggest(p: Project, info: dict | None = None, trained: dict | None = None) -> CivitaiFields:
    """The form fields for p's chosen epoch. info: sampler_info of one of its test images; trained: trained_info of
    its file. No strength range: the Test grid shows one strength only."""
    base, trained = base_model(p.lora.backend), trained or {}
    epochs = trained.get("epochs") or _epochs(p)
    return CivitaiFields(name=_title(p.name)[:100], version="v1.0",
                         tags=[CATEGORIES[_what(p)], "anime", base.lower()],
                         trigger_words=[p.lora.trigger] if p.lora.trigger else [], description=_description(p, info or {}),
                         strength=p.lora.strength, epochs=epochs, steps=trained.get("steps"),
                         notes=_notes(p, epochs, trained), mature=adult_rating(p) is not None)


def description_html(text: str) -> str:
    """The description as Civitai's editor has it: paragraphs (a blank line apart) and "- " lists."""
    out: list[str] = []
    para: list[str] = []
    items: list[str] = []

    def flush():
        if para:
            out.append(f"<p>{'<br>'.join(para)}</p>")
        if items:
            out.append("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")
        para.clear()
        items.clear()
    for line in (html.escape(x.strip(), quote=False) for x in text.splitlines()):
        if line.startswith("- "):
            if para:
                flush()
            items.append(line[2:].strip())
        elif line:
            if items:
                flush()
            para.append(line)
        else:
            flush()
    flush()
    return "".join(out)


# ---------- showcase images ----------
def showcase(p: Project) -> list[GridCell]:
    """The finished test images of the chosen epoch, by row. Never the old LoRA's column of a translated project."""
    if p.lora is None:
        return []
    return sorted((c for c in p.grid.cells if c.status == "done" and c.path and c.run_id == p.lora.run_id
                   and c.epoch == p.lora.epoch), key=lambda c: c.prompt)


def default_images(p: Project) -> list[str]:
    """The ids preselected: without the rows that test the prompt without the trigger."""
    return [c.id for c in showcase(p) if has_trigger(c.text, p.lora.trigger)]


def chosen_images(p: Project) -> list[str]:
    """The showcase images to use: the saved choice, else the default one. A choice of which nothing is left (made for
    another epoch or an older training) counts as none made; an empty one is kept."""
    offered = {c.id for c in showcase(p)}
    saved = p.civitai.images
    kept = [cid for cid in saved or [] if cid in offered]
    return default_images(p) if saved is None or (saved and not kept) else kept


def fingerprint(p: Project, fields: CivitaiFields) -> str:
    """What the prepared files depend on: another one means they are out of date."""
    data = [p.lora.run_id, p.lora.epoch, fields.model_dump(), chosen_images(p)]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


# ---------- files ----------
DIR = "civitai"  # in the project's folder


def prepared_files(project_dir: Path) -> list[str]:
    """The names of the prepared files: the LoRA first, then the images in order."""
    try:
        names = [f.name for f in (project_dir / DIR).iterdir() if f.is_file()]
    except OSError:
        return []
    return sorted(names, key=lambda n: (n.endswith(".png"), n))


def write_files(project_dir: Path, lora: Path, name: str, cells: list[GridCell]) -> None:
    """Fill <project>/civitai/ with <name>.safetensors and 01.png, 02.png, ... It is built next to the old folder and
    then takes its place, so a failure (OSError, ValueError) leaves the old one."""
    dest, run = project_dir / DIR, uuid.uuid4().hex[:8]  # own names: a leftover that is held open is no obstacle
    tmp, old = project_dir / f"{DIR}.tmp-{run}", project_dir / f"{DIR}.old-{run}"
    if not dest.exists() and (kept := next(iter(project_dir.glob(f"{DIR}.old-*")), None)):
        _retry(lambda: os.replace(kept, dest))  # a crash between the two renames below
    for left in [*project_dir.glob(f"{DIR}.tmp-*"), *project_dir.glob(f"{DIR}.old-*")]:
        shutil.rmtree(left, ignore_errors=True)
    tmp.mkdir()
    try:
        target = tmp / f"{name}.safetensors"
        try:
            os.link(lora, target)
        except OSError:  # a file system without hardlinks
            shutil.copy2(lora, target)
        lora_hash = autov3(lora) if cells else ""
        for i, c in enumerate(cells, start=1):
            src = project_dir / c.path
            with Image.open(src) as im:
                size = im.size
            clean_png(src, tmp / f"{i:02d}.png", parameters(c, sampler_info(src), size, name, lora_hash))
        if dest.exists():
            _retry(lambda: os.replace(dest, old))  # an antivirus holds new files for a moment
        try:
            _retry(lambda: os.replace(tmp, dest))
        except OSError:
            if old.exists():
                _retry(lambda: os.replace(old, dest))
            raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if dest.exists():
            shutil.rmtree(old, ignore_errors=True)


def autov3(path: Path) -> str:
    """The LoRA hash Civitai and A1111 use: SHA-256 of a safetensors file without its header, 12 digits."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(8 + int.from_bytes(f.read(8), "little"))
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:12]


def sampler_info(png: Path) -> dict:
    """{"steps", "sampler", "cfg"} an image was rendered with, from the graph ComfyUI saved in it; without what it
    does not say."""
    try:
        with Image.open(png) as im:
            graph = json.loads(im.info["prompt"])
        inputs = graph[find_node(graph, "IN_SEED")]["inputs"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, WorkflowError):
        return {}
    out = {}
    if isinstance(steps := inputs.get("steps"), int):
        out["steps"] = steps
    if isinstance(name := inputs.get("sampler_name"), str):
        out["sampler"] = SAMPLERS.get(name, name)
    if isinstance(cfg := inputs.get("cfg"), (int, float)):
        out["cfg"] = cfg
    return out


def _stem(model: str) -> str:
    """A model's name without its folder: "Anima\\x.safetensors" -> "x"."""
    return model.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".safetensors")


def parameters(cell: GridCell, info: dict, size: tuple[int, int], lora: str, lora_hash: str) -> str:
    """The image's generation data in A1111's format, which Civitai reads from an uploaded PNG."""
    line = lambda text: " ".join(text.split())
    details = [(label, info.get(key)) for label, key in (("Steps", "steps"), ("Sampler", "sampler"), ("CFG scale", "cfg"))]
    details += [("Seed", cell.seed), ("Size", f"{size[0]}x{size[1]}"), ("Model", _stem(cell.model)),
                ("Lora hashes", f'"{lora}: {lora_hash}"')]
    return "\n".join([
        f"{line(cell.text)} <lora:{lora}:{cell.strength:g}>",
        *([f"Negative prompt: {line(cell.negative)}"] if cell.negative.strip() else []),
        ", ".join(f"{k}: {v:g}" if isinstance(v, float) else f"{k}: {v}" for k, v in details if v is not None)])


def clean_png(src: Path, dest: Path, text: str) -> None:
    """src's pixels with text as the only metadata: ComfyUI's own holds the whole workflow with its file names."""
    meta = PngInfo()
    try:
        text.encode("latin-1")
        meta.add_text("parameters", text)
    except UnicodeEncodeError:
        meta.add_itxt("parameters", text)
    with Image.open(src) as im:
        rgb = im if im.mode in ("RGB", "RGBA", "L") else im.convert("RGB")
        clean = Image.frombytes(rgb.mode, rgb.size, rgb.tobytes())  # a new image: nothing of im.info comes along
    clean.save(dest, "PNG", pnginfo=meta)


# ---------- the draft's requests (read from the site's source, see civitai_api.py) ----------
def model_request(f: CivitaiFields) -> dict:
    return {"name": f.name, "description": description_html(f.description), "type": "LORA", "uploadType": "Created",
            "status": "Draft", "nsfw": f.mature, "tagsOnModels": [{"name": t} for t in f.tags]}


def version_request(p: Project, f: CivitaiFields, model_id: int) -> dict:
    return {"modelId": model_id, "name": f.version, "baseModel": base_model(p.lora.backend),
            "trainedWords": f.trigger_words, "epochs": f.epochs, "steps": f.steps,
            "description": description_html(f.notes), "settings": {
                "strength": f.strength, **{k: v for k, v in (("minStrength", f.min_strength),
                                                             ("maxStrength", f.max_strength)) if v is not None}},
            "status": "Draft", "uploadType": "Created", "usageControl": "Download"}


def image_meta(cell: GridCell, info: dict, lora: str, lora_hash: str) -> dict:
    """The generation data of an image: the site reads it from the PNG in the browser, so an upload must send it."""
    meta = {"prompt": cell.text, "negativePrompt": cell.negative or None, "steps": info.get("steps"),
            "sampler": info.get("sampler"), "cfgScale": info.get("cfg"), "seed": cell.seed, "Model": _stem(cell.model),
            "resources": [{"type": "lora", "name": lora, "weight": cell.strength, "hash": lora_hash}]}
    return {k: v for k, v in meta.items() if v is not None}
