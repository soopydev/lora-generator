"""ComfyUI API-format workflow templates. Nodes are addressed by their title (_meta.title)."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path


class WorkflowError(ValueError):
    pass


def load_workflow(path: Path | str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "nodes" in data:
        raise WorkflowError(f"{path} is a UI-format workflow; save it with Workflow -> Export (API)")
    return data


def patched(template: dict) -> dict:
    return copy.deepcopy(template)


def node_titles(wf: dict) -> dict[str, str]:
    return {nid: (node.get("_meta") or {}).get("title", "") for nid, node in wf.items()}


def has_node(wf: dict, title: str) -> bool:
    return title in node_titles(wf).values()


def find_node(wf: dict, title: str) -> str:
    ids = [nid for nid, t in node_titles(wf).items() if t == title]
    if not ids:
        raise WorkflowError(f"workflow has no node titled {title!r}")
    if len(ids) > 1:
        raise WorkflowError(f"workflow has {len(ids)} nodes titled {title!r}")
    return ids[0]


def set_input(wf: dict, title: str, key: str, value) -> None:
    wf[find_node(wf, title)]["inputs"][key] = value


def ref_slots(wf: dict, prefix: str = "IN_REF_") -> int:
    nums = sorted(int(m.group(1)) for t in node_titles(wf).values() if (m := re.fullmatch(re.escape(prefix) + r"(\d+)", t)))
    if nums != list(range(1, len(nums) + 1)):
        raise WorkflowError(f"{prefix}N nodes must be numbered 1..N without gaps, found {nums}")
    return len(nums)


def drop_refs_beyond(wf: dict, used: int, prefix: str = "IN_REF_") -> None:
    """Delete unused reference loaders and every input that links to them.
    Contract: IN_REF_k loaders connect directly to the encoder's optional image inputs."""
    removed = {
        nid for nid, t in node_titles(wf).items()
        if (m := re.fullmatch(re.escape(prefix) + r"(\d+)", t)) and int(m.group(1)) > used
    }
    for nid in removed:
        del wf[nid]
    for node in wf.values():
        inputs = node.get("inputs", {})
        for key in [k for k, v in inputs.items() if isinstance(v, list) and len(v) == 2 and str(v[0]) in removed]:
            del inputs[key]


def _links(node: dict) -> list[str]:
    return [str(v[0]) for v in node.get("inputs", {}).values() if isinstance(v, list) and len(v) == 2]


def check_ref_wiring(wf: dict, encoder_title: str = "IN_PROMPT", prefix: str = "IN_REF_") -> list[str]:
    """Each IN_REF_k must feed exactly encoder.images.image_k, directly. Slot order defines <imageN>
    in the prompt (and image_1 is the edit target), and drop_refs_beyond relies on direct links."""
    try:
        encoder = find_node(wf, encoder_title)
    except WorkflowError as e:
        return [str(e)]
    problems = []
    for nid, title in node_titles(wf).items():
        m = re.fullmatch(re.escape(prefix) + r"(\d+)", title)
        if not m:
            continue
        users = [(oid, key) for oid, node in wf.items() for key, v in node.get("inputs", {}).items()
                 if isinstance(v, list) and len(v) == 2 and str(v[0]) == nid]
        expected = (encoder, f"images.image_{m.group(1)}")
        if users != [expected]:
            found = ", ".join(f"node {o}.{k}" for o, k in users) or "nothing"
            problems.append(f"{title} must connect directly and only to {encoder_title}.{expected[1]} (it feeds {found})")
    return problems


def chain_loras(wf: dict, loras: list[tuple[str, float]]) -> dict:
    """A copy of wf with one loader per LoRA, in a row, in place of its IN_LORA node; none: the model as it is."""
    wf = copy.deepcopy(wf)
    nid = find_node(wf, "IN_LORA")
    node = wf.pop(nid)
    last = [node["inputs"]["model"], node["inputs"].get("clip")]  # LoraLoaderModelOnly has no clip
    for i, (name, strength) in enumerate(loras, start=1):
        new = copy.deepcopy(node)
        new["_meta"] = {"title": f"LoRA {i}"}
        new["inputs"] |= {"lora_name": name, "strength_model": strength, "model": last[0]}
        if last[1] is not None:
            new["inputs"] |= {"strength_clip": strength, "clip": last[1]}
        wf[f"{nid}_{i}"] = new
        last = [[f"{nid}_{i}", 0], [f"{nid}_{i}", 1] if last[1] is not None else None]
    for other in wf.values():
        for key, v in other.get("inputs", {}).items():
            if isinstance(v, list) and len(v) == 2 and str(v[0]) == nid:
                other["inputs"][key] = last[v[1]]
    return wf


CONTROLNET = "Qwen-Image-2.1-Fun-Controlnet-Union.safetensors"  # alibaba-pai, models/model_patches


def with_control(wf: dict, image: str, strength: float, end: float = 0.6, patch: str = CONTROLNET) -> dict:
    """A copy of an edit graph whose sampler model runs through the Qwen-Image-2.1 Fun ControlNet-Union, with `image`
    (an uploaded control map) as the control. Lllite-style: nothing but the sampler's model input changes."""
    wf = copy.deepcopy(wf)
    users = [n for n in wf.values()
             if n["class_type"] in ("KSampler", "CFGGuider") and isinstance(n["inputs"].get("model"), list)]
    vaes = [k for k, n in wf.items() if n["class_type"] == "VAELoader"]
    if len(users) != 1 or len(vaes) != 1:
        raise WorkflowError("a ControlNet needs exactly one KSampler / CFGGuider and one VAELoader")
    nid = max((int(k) for k in wf if k.isdigit()), default=0) + 1  # subgraph exports also have ids like "57:12"
    loader, img, cn = str(nid), str(nid + 1), str(nid + 2)
    wf[loader] = {"class_type": "ModelPatchLoader", "inputs": {"name": patch}, "_meta": {"title": "ControlNet"}}
    wf[img] = {"class_type": "LoadImage", "inputs": {"image": image}, "_meta": {"title": "IN_CONTROL"}}
    wf[cn] = {"class_type": "QwenImageDiffsynthControlnet", "_meta": {"title": "Apply ControlNet"},
              "inputs": {"model": users[0]["inputs"]["model"], "model_patch": [loader, 0], "vae": [vaes[0], 0],
                         "image": [img, 0], "strength": strength, "start_percent": 0.0, "end_percent": end}}
    users[0]["inputs"]["model"] = [cn, 0]
    return wf


def _options(spec) -> list | None:
    if not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options")
    return None


def validate_against(wf: dict, object_info: dict) -> list[str]:
    """Report node types and model/combo values that the running ComfyUI does not have."""
    problems: list[str] = []
    for nid, node in wf.items():
        cls = node["class_type"]
        title = (node.get("_meta") or {}).get("title") or cls
        if cls not in object_info:
            problems.append(f"missing node type {cls} (node {nid} '{title}') - install the custom node")
            continue
        if cls in ("LoadImage", "LoraLoaderModelOnly"):
            continue  # the app uploads its images and links its LoRAs itself
        spec = object_info[cls].get("input", {})
        allspec = {**spec.get("required", {}), **spec.get("optional", {})}
        for key, value in node.get("inputs", {}).items():
            if not isinstance(value, str) or key not in allspec:
                continue
            opts = _options(allspec[key])
            if opts and value not in opts:
                problems.append(f"'{title}': {key}={value!r} not available (missing model?)")
    return problems
