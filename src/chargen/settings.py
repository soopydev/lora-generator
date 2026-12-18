"""App settings in <projects>/_settings.json, and the checks of the MOSS setup. Today the settings hold the layout
values of the regional LoRA node (MossRegionalLora) that `chargen discover-layout` measured, and the ComfyUI version
they were measured on: a ComfyUI update can change where MOSS-Image puts its tokens, and the node only applies LoRAs
(strict mode) when its layout values are right."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

FILE = "_settings.json"
LAYOUT_KEYS = ("text_position", "image_order", "source_tokens")
REGIONAL_NODE = "MossRegionalLora"
REGIONAL_NODE_PIN = "csywtf/comfyui-moss-image-fancy-bbox at commit c4d74f6"


def load_settings(root: Path | str) -> dict:
    try:
        data = json.loads((Path(root) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(root: Path | str, data: dict) -> None:
    """Atomic: the web server reads the file while the CLI may write it."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / (FILE + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, root / FILE)


def layout(root: Path | str) -> dict[str, str] | None:
    """The measured layout values, None when they were never measured (or only partly)."""
    data = load_settings(root).get("layout")
    if isinstance(data, dict) and all(isinstance(data.get(k), str) and data[k] for k in LAYOUT_KEYS):
        return {k: data[k] for k in LAYOUT_KEYS}
    return None


def parse_layout_report(text: str) -> dict[str, str]:
    """The values MossLayoutDiscovery's report says to set. source_tokens is only measured with an edit image; for
    text-to-image 'none' is exact (the report says so). ValueError naming the value the report did not establish."""
    out = {}
    for key in LAYOUT_KEYS:
        m = re.search(rf"^\s*{key}\s*=\s*([A-Za-z_]+)", text, re.MULTILINE)
        if m and m.group(1) != "NOT":
            out[key] = m.group(1)
        elif key == "source_tokens":
            out[key] = "none"
        else:
            raise ValueError(f"the discovery report did not establish {key}: read the report (its problems section) "
                             "and run it again")
    return out


def moss_unets(object_info: dict) -> list[str]:
    """The MOSS-Image models ComfyUI's UNETLoader lists (any name or subfolder backends.for_model gives MOSS)."""
    from .backends import for_model
    spec = (((object_info.get("UNETLoader") or {}).get("input") or {}).get("required") or {}).get("unet_name")
    names = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], list) else []
    return [n for n in names if isinstance(n, str) and (b := for_model(n)) is not None and b.key == "moss"]


def check_moss(object_info: dict | None, folders: dict[str, list[str]], root: Path | str,
               version: str) -> tuple[list[str], list[str]]:
    """(problems, warnings) of the MOSS-Image setup against the running ComfyUI: a MOSS model, its text encoder and
    VAE (training finds them in ComfyUI's folders), the regional node and its measured layout values (scenes).
    Without any MOSS model it is one warning, not a problem per missing piece: an Anima-only setup still works.
    object_info None: ComfyUI's node list could not be read, so models and nodes are not checked."""
    from .backends import _MOSS_FILES, MOSS
    if object_info is not None and not moss_unets(object_info):
        return [], [f"MOSS-Image is not set up (new projects test and train on it): put a MOSS-Image model "
                f"({MOSS.default_model}, or MOSS-Image Base/SFT) into ComfyUI's diffusion_models, "
                f"{_MOSS_FILES['TE'][1]} into text_encoders and {_MOSS_FILES['VAE'][1]} into vae; for scenes also "
                f"install {REGIONAL_NODE_PIN} and run `uv run chargen discover-layout`"]
    problems, warnings = [], []
    found = MOSS.training_models(folders, "")
    if missing := [name for var, (_, name) in _MOSS_FILES.items() if found[var] is None]:
        problems.append(f"MOSS-Image training needs {' and '.join(missing)} in ComfyUI's model folders "
                        "(text_encoders, vae)")
    if object_info is not None and REGIONAL_NODE not in object_info:
        problems.append(f"the regional LoRA node {REGIONAL_NODE} is not installed (scenes need it): clone "
                        f"{REGIONAL_NODE_PIN} into ComfyUI's custom_nodes and restart ComfyUI")
        return problems, warnings  # its layout values are measured once it is there
    settings = load_settings(root)
    if layout(root) is None:
        problems.append("the regional node's layout values were never measured (scenes need them): run "
                        "`uv run chargen discover-layout` with ComfyUI running")
    elif version and settings.get("layout_comfy") != version:
        warnings.append(f"ComfyUI is {version} now, the layout values were measured on "
                        f"{settings.get('layout_comfy') or 'an unknown version'}: run `uv run chargen discover-layout` "
                        "again")
    return problems, warnings


CIVITAI_KEYS = ("CIVITAI_API_KEY", "CIVITAI_TOKEN")


def civitai_key(root: Path | str) -> str | None:
    """The user's Civitai API key: from the environment, else from the .env file next to the projects folder (git
    ignores it). Read anew each time, so a changed key needs no restart. Never shown, logged or stored elsewhere."""
    for name in CIVITAI_KEYS:
        if value := os.environ.get(name, "").strip():
            return value
    try:
        lines = (Path(root).resolve().parent / ".env").read_text(encoding="utf-8-sig").splitlines()
    except (OSError, ValueError):
        return None
    for line in lines:
        name, eq, value = line.strip().removeprefix("export ").partition("=")
        if eq and name.strip() in CIVITAI_KEYS and (value := value.strip().strip("\"'").strip()):
            return value
    return None


# A folder named basalt in the home folder unless the settings file names another
BASALT_DEFAULTS = {"dir": str(Path.home() / "basalt"), "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "port": 8080}


def basalt_settings(root: Path | str) -> dict:
    """Where Basalt is (key "basalt" of the settings file): its folder, the model file (relative to the folder, or
    absolute) and the server's port. A missing, empty or wrongly typed value is the default."""
    data = load_settings(root).get("basalt")
    data = data if isinstance(data, dict) else {}
    return {k: v if type(v := data.get(k)) is type(default) and v else default for k, default in BASALT_DEFAULTS.items()}
