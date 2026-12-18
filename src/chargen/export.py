"""Write a kohya sd-scripts dataset for Anima: images, captions, dataset.toml, example training command."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path, PureWindowsPath

from PIL import Image

from .models import Project, Shot
from .store import ProjectStore

SEPARATOR = "---===---"  # kohya multiline_caption_separator default


class ExportError(ValueError):
    pass


def target_size(w: int, h: int, area: int = 1024 * 1024, step: int = 64) -> tuple[int, int]:
    scale = min(1.0, math.sqrt(area / (w * h)))
    return max(step, int(w * scale) // step * step), max(step, int(h * scale) // step * step)


def flatten_on_white(img: Image.Image) -> Image.Image:
    """RGB copy with any transparency composited onto white (convert("RGB") alone keeps hidden colors)."""
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


def resize_for_training(img: Image.Image) -> Image.Image:
    img = flatten_on_white(img)
    tw, th = target_size(*img.size)
    s = max(tw / img.width, th / img.height)
    img = img.resize((max(tw, round(img.width * s)), max(th, round(img.height * s))), Image.LANCZOS)
    left, top = (img.width - tw) // 2, (img.height - th) // 2
    return img.crop((left, top, left + tw, top + th))


def caption_text(shot: Shot, fmt: str, rating: str = "safe") -> str:
    # Each caption must be a single line: without enable_multiline_caption kohya reads only line 1. The rating
    # leads, as in Anima's own training captions (rating before 1girl).
    tags, nl = " ".join(shot.tags_caption.split()), " ".join(shot.nl_caption.split())
    return {
        "multi": f"{rating}, {nl}\n{SEPARATOR}\n{rating}, {tags}",
        "tags": f"{rating}, {tags}",
        "nl": f"{rating}, {nl}",
        "single": f"{rating}, {tags}. {nl}",
    }[fmt]


def exported_rating(dataset_dir: Path) -> str | None:
    """The rating the dataset in dataset_dir was exported with; None for an export from before ratings (its
    captions have no rating tag; those projects were all safe)."""
    try:
        return json.loads((dataset_dir / "export.json").read_text(encoding="utf-8"))["rating"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def rating_mismatch(project: Project, dataset_dir: Path) -> str | None:
    """Why the dataset in dataset_dir cannot be trained for project as it is now, else None: its captions lead with
    another rating. Checked when a training is queued and again when it runs (the CLI goes straight to the run)."""
    exported = exported_rating(dataset_dir) or "safe"
    if exported == project.rating:
        return None
    return f"the dataset was exported as {exported} and the project is now {project.rating}: export the dataset again"


def _missing_caption(shot: Shot, fmt: str) -> bool:
    need_tags = fmt in ("multi", "tags", "single")
    need_nl = fmt in ("multi", "nl", "single")
    return (need_tags and not shot.tags_caption.strip()) or (need_nl and not shot.nl_caption.strip())


def dataset_items(project: Project) -> list[Shot]:
    return [s for s in project.shots if not s.rejected and s.approved_path()]


def dataset_toml(image_dir: Path, fmt: str, repeats: int) -> str:
    lines = [
        "[general]",
        "enable_bucket = true",
        "resolution = [1024, 1024]",
        "min_bucket_reso = 512",
        "max_bucket_reso = 2048",
        "bucket_reso_steps = 64",
        'caption_extension = ".txt"',
    ]
    if fmt == "multi":
        lines.append("enable_multiline_caption = true")
    lines += [
        "",
        "[[datasets]]",
        "batch_size = 1",
        "",
        "  [[datasets.subsets]]",
        f"  image_dir = {json.dumps(image_dir.as_posix(), ensure_ascii=False)}",  # TOML forbids \ud83d escapes
        f"  num_repeats = {repeats}",
        "",
    ]
    return "\n".join(lines)


_REPO_ROOT = Path(__file__).resolve().parents[2]  # where `uv run chargen` works

# The files anima_train_network.py needs, by ComfyUI model folder; the first matching name wins.
TRAINING_MODELS = {
    "DIT": ("diffusion_models", ["anima-base-v1.0.safetensors", "anima-base*.safetensors"]),
    "QWEN3": ("text_encoders", ["qwen_3_06b_base.safetensors", "qwen_3_06b*.safetensors"]),
    "VAE": ("vae", ["qwen_image_vae.safetensors"]),
}


def find_training_models(folder_paths: dict[str, list[str]]) -> dict[str, Path | None]:
    """Locate the training models in ComfyUI's model folders (as reported by its /internal/folder_paths)."""
    found: dict[str, Path | None] = {}
    for var, (folder, patterns) in TRAINING_MODELS.items():
        found[var] = next((hit for pattern in patterns for d in folder_paths.get(folder, [])
                           for hit in sorted(Path(d).glob(pattern)) if hit.is_file()), None)
    return found


def train_bat(project_name: str, repo_root: Path) -> str:
    """A double-clickable launcher: trains this project's LoRA through `uv run chargen train` in the project."""
    root = str(PureWindowsPath(repo_root)).replace("%", "%%")  # cmd expands %VAR%: literal percents are doubled
    lines = [
        "@echo off",
        "chcp 65001 >nul",
        f'REM Trains the "{project_name}" LoRA with kohya sd-scripts in chargen\'s uv training environment.',
        "REM Once per machine:  uv run chargen setup-training",
        f'REM Options, e.g.:     uv run chargen train "{project_name}" --epochs 8 --dim 16 --lr 1e-4'
        " (--dry-run prints the command)",
        rf"REM Output: projects\{project_name}\lora\ (Anima also writes *_comfy.safetensors files for ComfyUI)",
        f'cd /d "{root}"',
        f'uv run chargen train "{project_name}"',
        "pause",
    ]
    return "\n".join(lines) + "\n"


def export_dataset(store: ProjectStore, name: str) -> Path:
    project = store.load(name)
    fmt = project.options.caption_format
    items = dataset_items(project)
    if not items:
        raise ExportError("no approved images to export")
    missing = [s.id for s in items if _missing_caption(s, fmt)]
    if missing:
        raise ExportError("missing captions for: " + ", ".join(missing))
    from .rating import ADULT_ONLY, generation_block, item_minor_tags  # local: kept next to their only use

    def load(other: str):  # a cast character, for the guard (never this project's own lock: it is not held here)
        try:
            return store.load(other)
        except (OSError, ValueError):
            return None
    if block := generation_block(project, load):
        raise ExportError(block)
    if project.rating in ADULT_ONLY:
        minors = [s.id for s in items if item_minor_tags(project, s)]
        if minors:
            raise ExportError(f"{project.rating} projects are adults only; the tagger reads a minor in: "
                              + ", ".join(minors) + " (reject them or approve another image)")

    out = store.dir(name) / "dataset"
    shutil.rmtree(out, ignore_errors=True)
    if out.exists():
        raise ExportError(f"could not clear {out}: is it open in Explorer or used by a running training?")
    images = out / "images"
    images.mkdir(parents=True)
    for shot in items:
        with Image.open(store.path(name, shot.approved_path())) as img:
            resize_for_training(img).save(images / f"{shot.id}.png")
        (images / f"{shot.id}.txt").write_text(caption_text(shot, fmt, project.rating), encoding="utf-8")

    (out / "dataset.toml").write_text(dataset_toml(images.resolve(), fmt, project.options.num_repeats), encoding="utf-8")
    # what training checks against the project: a rating changed since means the captions lead with the old one
    (out / "export.json").write_text(json.dumps({"rating": project.rating}), encoding="utf-8")
    (out / "train_example.bat").write_text(train_bat(name, _REPO_ROOT), encoding="utf-8")
    from .kinds import kind_of  # local: kinds.character -> lora_grid -> export would be an import cycle
    prefix = kind_of(project).export_prefix
    (out / f"{prefix}_bible.json").write_text(project.bible.model_dump_json(indent=2), encoding="utf-8")
    sheet = store.dir(name) / "sheet" / "composite.png"
    if sheet.exists():
        shutil.copyfile(sheet, out / f"{prefix}_sheet.png")
    return out
