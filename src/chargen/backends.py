"""Image backends (design 2026-12-07): what is specific to a model family for training, testing and rendering
LoRAs. Dataset generation (Qwen-Image) and the captions are not part of a backend. A backend is derived from the
base model's file name, so the Test grid's model is the one place that decides it."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class TrainDefaults:
    epochs: int
    dim: int
    lr: float
    save_every: int


@dataclass(frozen=True)
class Backend:
    key: str                 # "anima" | "moss"
    label: str
    template: str            # Workflows attribute: one image with one LoRA, titled like test.json
    default_model: str
    negative: str            # default negative for the Test grid, regularization images and portraits
    defaults: TrainDefaults
    converts: bool           # sd-scripts LoRAs need a ComfyUI copy (<stem>_comfy.safetensors)
    regions: bool            # per-box LoRAs (MossRegionalLora)
    words: tuple[str, ...]   # lower-case substrings of a model file name that select this backend
    # (training_dir, dataset_dir, trigger, caption_format, models, settings) -> argv
    train_command: Callable[..., list[str]]
    # (ComfyUI model folders, base model) -> the files training needs, None where missing
    training_models: Callable[[dict[str, list[str]], str], dict[str, Path | None]]
    plans_vram: bool = False  # train_command takes vram= (training.moss_vram_plan of the measured free VRAM)


def _anima_command(*args, **kw) -> list[str]:
    from .training import train_command  # local: training imports backends
    return train_command(*args, **kw)


def _anima_models(folders: dict[str, list[str]], model: str) -> dict[str, Path | None]:
    from .export import find_training_models  # trains anima-base whatever the grid renders with (model card)
    return find_training_models(folders)


ANIMA = Backend(
    key="anima", label="Anima", template="test", default_model="anima-base-v1.0.safetensors",
    negative=("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, "
              "chromatic aberration"),
    defaults=TrainDefaults(epochs=10, dim=32, lr=2e-5, save_every=2), converts=True, regions=False,
    words=("anima",), train_command=_anima_command, training_models=_anima_models)

_MOSS_FILES = {"TE": ("text_encoders", "qwen3.5_9b_int8_convrot.safetensors"), "VAE": ("vae", "flux2-vae.safetensors")}


def _find(folders: dict[str, list[str]], folder: str, name: str) -> Path | None:
    rel = name.replace("\\", "/")  # ComfyUI names models in subfolders with os.sep
    return next((Path(d) / rel for d in folders.get(folder, []) if (Path(d) / rel).is_file()), None)


def _moss_models(folders: dict[str, list[str]], model: str) -> dict[str, Path | None]:
    """The DiT is the model the grid renders with (the fine-tune is trained on directly); TE and VAE are fixed."""
    return {"DIT": _find(folders, "diffusion_models", model) if model else None,
            **{var: _find(folders, folder, name) for var, (folder, name) in _MOSS_FILES.items()}}


def _moss_command(*args, **kw) -> list[str]:
    from .training import moss_train_command  # local: training imports backends
    return moss_train_command(*args, **kw)


# hassakuMoss2's embedded workflow and the 2026-12-06 spike; 4 epochs at the project's 10 repeats are about the
# spike's 8 at 4 (its best epochs)
MOSS = Backend(
    key="moss", label="MOSS-Image", template="moss_test", default_model="hassakuMoss2.safetensors",
    negative="worst quality, low quality, watermark, jpeg artifacts, blurry",
    defaults=TrainDefaults(epochs=4, dim=16, lr=1e-4, save_every=1), converts=False, regions=True,
    words=("moss",), train_command=_moss_command, training_models=_moss_models, plans_vram=True)

BACKENDS: dict[str, Backend] = {"anima": ANIMA, "moss": MOSS}  # order matters: a name with both words is Anima


def get(key: str) -> Backend:
    return BACKENDS[key]


def _claims(text: str) -> Backend | None:
    return next((b for b in BACKENDS.values() if any(w in text for w in b.words)), None)


def for_model(model: str) -> Backend | None:
    """The backend a base model belongs to, from its file name, else from its folders (ComfyUI lists models in
    subfolders as "Anima\\custom.safetensors"); None when none claims it."""
    path = model.replace("\\", "/").lower()
    return _claims(path.rsplit("/", 1)[-1]) or _claims(path)
