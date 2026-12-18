"""Write chargen's three ComfyUI API-format workflow templates (plan Task 0b title contract).

Graphs mirror ComfyUI's official templates "Qwen Image 2.1: Image Edit" (KSampler, 25 steps, cfg 1,
euler/simple) and "Qwen Image 2.1 Turbo: Image edit" (SamplerCustomAdvanced, 8 manual sigmas, cfg 1),
minus the optional prompt-enhancer branch. Usage: build_workflows.py <out_dir>
"""
import json
import sys
from pathlib import Path

UNET_FULL = "qwen_image_2.1_int8_convrot.safetensors"
UNET_TURBO = "qwen_image_2.1_turbo_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"
TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
REF_SLOTS = 10
PLACEHOLDER = "chargen_placeholder.png"  # always replaced (or the loader dropped) before queueing


def node(class_type, title, **inputs):
    return {"class_type": class_type, "inputs": inputs, "_meta": {"title": title}}


def edit_graph(turbo: bool) -> dict:
    wf = {
        "1": node("UNETLoader", "Load Diffusion Model", unet_name=UNET_TURBO if turbo else UNET_FULL, weight_dtype="default"),
        "2": node("QwenImage21Cache", "Qwen Image 2.1 Cache", model=["1", 0], device="auto", dtype="default"),
        "3": node("CLIPLoader", "Load Text Encoder", clip_name=TEXT_ENCODER, type="qwen_image", device="default"),
        "4": node("VAELoader", "Load VAE", vae_name=VAE),
    }
    encoder = {"clip": ["3", 0], "prompt": "", "negative_prompt": "", "resolution": 1024, "vae": ["4", 0]}
    for k in range(1, REF_SLOTS + 1):
        nid = str(10 + k)
        wf[nid] = node("LoadImage", f"IN_REF_{k}", image=PLACEHOLDER)
        encoder[f"images.image_{k}"] = [nid, 0]  # direct link: IN_REF_k -> images.image_k
    wf["30"] = node("TextEncodeQwenImage21", "IN_PROMPT", **encoder)
    wf["31"] = node("EmptyLatentImage", "IN_LATENT", width=1024, height=1536, batch_size=1)
    if turbo:
        wf["32"] = node("RandomNoise", "IN_SEED", noise_seed=0)
        wf["33"] = node("CFGGuider", "CFG Guider", model=["2", 0], positive=["30", 0], negative=["30", 1], cfg=1.0)
        wf["34"] = node("KSamplerSelect", "Sampler", sampler_name="euler")
        wf["35"] = node("ManualSigmas", "Turbo Sigmas (8 steps)", sigmas=TURBO_SIGMAS)
        wf["36"] = node("SamplerCustomAdvanced", "Sample", noise=["32", 0], guider=["33", 0], sampler=["34", 0],
                        sigmas=["35", 0], latent_image=["31", 0])
        samples = ["36", 0]
    else:
        wf["32"] = node("KSampler", "IN_SEED", model=["2", 0], seed=0, steps=25, cfg=1.0, sampler_name="euler",
                        scheduler="simple", positive=["30", 0], negative=["30", 1], latent_image=["31", 0], denoise=1.0)
        samples = ["32", 0]
    wf["40"] = node("VAEDecode", "VAE Decode", samples=samples, vae=["4", 0])
    wf["41"] = node("SaveImage", "OUT_IMAGE", images=["40", 0], filename_prefix="chargen/shot" if turbo else "chargen/sheet")
    return wf


def describe_graph() -> dict:
    return {
        "1": node("LoadImage", "IN_IMAGE", image=PLACEHOLDER),
        "2": node("WD14Tagger|pysssss", "Tagger", image=["1", 0], model="wd-eva02-large-tagger-v3", threshold=0.35,
                  character_threshold=0.85, replace_underscore=False, trailing_comma=False, exclude_tags=""),
        "3": node("PreviewAny", "OUT_TAGS", source=["2", 0]),
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, wf in {"sheet": edit_graph(turbo=False), "shot": edit_graph(turbo=True), "describe": describe_graph()}.items():
        (out / f"{name}.json").write_text(json.dumps(wf, indent=2) + "\n", encoding="utf-8")
        print("wrote", out / f"{name}.json")
