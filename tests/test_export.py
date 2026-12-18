import io
import tomllib

import pytest
from PIL import Image

from pathlib import Path

from chargen.export import (
    ExportError, caption_text, dataset_toml, export_dataset, resize_for_training, target_size, train_bat,
)
from chargen.models import Candidate, Shot
from chargen.store import ProjectStore


def _png(size, mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, (10, 20, 30, 0) if mode == "RGBA" else (10, 20, 30)).save(buf, "PNG")
    return buf.getvalue()


def test_target_size():
    assert target_size(2048, 2048) == (1024, 1024)
    assert target_size(1024, 1536) == (832, 1216)
    assert target_size(800, 600) == (768, 576)  # never upscales


def test_resize_flattens_alpha_on_white():
    img = Image.open(io.BytesIO(_png((2048, 2048), "RGBA")))
    out = resize_for_training(img)
    assert out.size == (1024, 1024) and out.mode == "RGB"
    assert out.getpixel((0, 0)) == (255, 255, 255)


def _shot(**kw):
    base = dict(id="s001", framing="portrait", angle="front", pose="standing", expression="smile", background="white",
                tags_caption="1girl, solo, abc", nl_caption="abc smiles.")
    return Shot(**(base | kw))


def test_caption_formats():
    s = _shot()
    assert caption_text(s, "multi") == "safe, abc smiles.\n---===---\nsafe, 1girl, solo, abc"
    assert caption_text(s, "tags") == "safe, 1girl, solo, abc"
    assert caption_text(s, "nl") == "safe, abc smiles."
    assert caption_text(s, "single") == "safe, 1girl, solo, abc. abc smiles."  # once, at the very front
    assert caption_text(s, "tags", "explicit") == "explicit, 1girl, solo, abc"


def test_export_writes_dataset(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", _png((10, 10)))
    (tmp_path / "demo" / "shots" / "s001_c1.png").write_bytes(_png((1024, 1536)))

    def setup(p):
        p.bible.trigger = "abc"
        p.shots = [
            _shot(candidates=[Candidate(id="c1", seed=1, status="done", path="shots/s001_c1.png")], approved="c1"),
            _shot(id="s002", rejected=True),
        ]
    store.update("demo", setup)

    out = export_dataset(store, "demo")
    assert (out / "images" / "s001.png").exists()
    assert Image.open(out / "images" / "s001.png").size == (832, 1216)
    assert (out / "images" / "s001.txt").read_text(encoding="utf-8").startswith("safe, abc smiles.\n---===---\n")
    assert not (out / "images" / "s002.png").exists()
    cfg = tomllib.loads((out / "dataset.toml").read_text(encoding="utf-8"))
    assert cfg["general"]["enable_multiline_caption"] is True
    assert cfg["datasets"][0]["subsets"][0]["num_repeats"] == 10
    bat = (out / "train_example.bat").read_text(encoding="utf-8")
    assert 'uv run chargen train "demo"' in bat
    assert (out / "character_bible.json").exists()  # named after the project kind


def test_export_requires_captions(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", _png((10, 10)))
    store.update("demo", lambda p: p.shots.append(_shot(nl_caption="", candidates=[Candidate(id="c1", seed=1, status="done", path="input/source.png")], approved="c1")))
    with pytest.raises(ExportError, match="s001"):
        export_dataset(store, "demo")


def _project_with_one_shot(tmp_path, fmt="multi"):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", _png((10, 10)))
    (tmp_path / "demo" / "shots" / "s001_c1.png").write_bytes(_png((1024, 1536)))

    def setup(p):
        p.bible.trigger = "abc"
        p.options.caption_format = fmt
        p.shots = [_shot(candidates=[Candidate(id="c1", seed=1, status="done", path="shots/s001_c1.png")], approved="c1")]
    store.update("demo", setup)
    return store


def test_single_line_formats_cache_text_encoder_and_flatten_whitespace(tmp_path):
    store = _project_with_one_shot(tmp_path, "tags")
    store.update("demo", lambda p: setattr(p.shots[0], "tags_caption", "1girl,\n solo,   abc"))
    out = export_dataset(store, "demo")
    assert "enable_multiline_caption" not in (out / "dataset.toml").read_text(encoding="utf-8")
    assert (out / "images" / "s001.txt").read_text(encoding="utf-8") == "safe, 1girl, solo, abc"  # kohya reads line 1 only


def test_reexport_drops_unapproved_and_empty_export_fails(tmp_path):
    store = _project_with_one_shot(tmp_path)
    out = export_dataset(store, "demo")
    assert (out / "images" / "s001.png").exists()
    store.update("demo", lambda p: setattr(p.shots[0], "rejected", True))
    with pytest.raises(ExportError, match="no approved images"):
        export_dataset(store, "demo")
    store.update("demo", lambda p: p.shots.append(_shot(
        id="s002", candidates=[Candidate(id="c1", seed=1, status="done", path="shots/s001_c1.png")], approved="c1")))
    out = export_dataset(store, "demo")
    assert not (out / "images" / "s001.png").exists() and (out / "images" / "s002.png").exists()


def test_bat_runs_the_project_training_command():
    bat = train_bat("Rika", Path("D:/code/100%/chargen"))
    assert "chcp 65001 >nul" in bat
    assert r'cd /d "D:\code\100%%\chargen"' in bat
    assert 'uv run chargen train "Rika"' in bat and "setup-training" in bat


def test_toml_keeps_non_ascii_paths():
    import tomllib
    path = "C:/Bilder/\u00fcber/\U0001F600"
    toml = dataset_toml(Path(path), "multi", 3)
    assert "\\u" not in toml
    assert tomllib.loads(toml)["datasets"][0]["subsets"][0]["image_dir"] == path


def test_training_models_are_found_in_comfy_model_folders(tmp_path):
    from chargen.export import find_training_models
    unet, enc, vae = (tmp_path / d for d in ("unet", "text_encoders", "vae"))
    for d in (unet, enc, vae):
        d.mkdir()
    (unet / "anima-base-v1.0.safetensors").write_bytes(b"")
    (enc / "qwen_3_06b_base.safetensors").write_bytes(b"")
    folders = {"diffusion_models": [str(tmp_path / "missing"), str(unet)], "text_encoders": [str(enc)],
               "vae": [str(vae)]}
    found = find_training_models(folders)
    assert found == {"DIT": unet / "anima-base-v1.0.safetensors", "QWEN3": enc / "qwen_3_06b_base.safetensors",
                     "VAE": None}  # not installed: the placeholder stays
    assert find_training_models({}) == {"DIT": None, "QWEN3": None, "VAE": None}


def test_export_records_the_rating(tmp_path):
    from chargen.export import exported_rating
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", _png((10, 10)))
    (tmp_path / "demo" / "shots" / "s001_c1.png").write_bytes(_png((1024, 1536)))

    def setup(p):
        p.rating, p.options.caption_format = "nsfw", "tags"
        p.shots = [_shot(candidates=[Candidate(id="c1", seed=1, status="done", path="shots/s001_c1.png")],
                         approved="c1")]
    store.update("demo", setup)
    out = export_dataset(store, "demo")
    assert (out / "images" / "s001.txt").read_text(encoding="utf-8") == "nsfw, 1girl, solo, abc"
    assert exported_rating(out) == "nsfw"
    assert exported_rating(tmp_path / "nowhere") is None  # an export from before ratings: no rating in its captions


def test_export_refuses_an_approved_minor_in_an_adult_project(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", _png((10, 10)))
    (tmp_path / "demo" / "shots" / "s001_c1.png").write_bytes(_png((1024, 1536)))

    def setup(p):
        p.rating = "nsfw"
        p.shots = [_shot(candidates=[Candidate(id="c1", seed=1, status="done", path="shots/s001_c1.png",
                                               tags=["1girl", "loli"])], approved="c1")]
    store.update("demo", setup)
    with pytest.raises(ExportError, match="reads a minor in: s001"):
        export_dataset(store, "demo")
    store.update("demo", lambda p: setattr(p, "rating", "safe"))
    export_dataset(store, "demo")  # the guard is for nsfw/explicit projects only


def test_export_refuses_a_blocked_project(tmp_path):
    from chargen.models import Tag, TagCategory
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", _png((10, 10)))
    (tmp_path / "demo" / "shots" / "s001_c1.png").write_bytes(_png((1024, 1536)))

    def setup(p):
        p.rating = "explicit"
        p.bible.tags = [Tag(name="aged down", category=TagCategory.OTHER)]
        p.shots = [_shot(candidates=[Candidate(id="c1", seed=1, status="done", path="shots/s001_c1.png")],
                         approved="c1")]
    store.update("demo", setup)
    with pytest.raises(ExportError, match="adults only: bible: aged down"):
        export_dataset(store, "demo")


def test_export_reads_uploads_through_their_caption_pass(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", _png((10, 10)))
    (tmp_path / "demo" / "shots" / "s001_c1.png").write_bytes(_png((1024, 1536)))

    def setup(p):  # an upload: no tagger reading on the candidate, only in the caption
        p.rating = "explicit"
        p.shots = [_shot(tags_caption="1girl, child, solo",
                         candidates=[Candidate(id="c1", seed=1, status="done", path="shots/s001_c1.png")],
                         approved="c1")]
    store.update("demo", setup)
    with pytest.raises(ExportError, match="reads a minor in: s001"):
        export_dataset(store, "demo")
