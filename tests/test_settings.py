"""App settings (projects/_settings.json) and the checks of the MOSS setup: the regional node, its measured layout
values, the training files."""
import pytest

from chargen.settings import LAYOUT_KEYS, layout, load_settings, parse_layout_report, save_settings

# the format of MossLayoutDiscovery's report (discovery.render_config at c4d74f6), shortened
REPORT = """[MOSS Layout Discovery] probing 2 patches
---- set these on MOSS-Image Regional LoRA + Layout Prompt ----
Advanced (in the editor's Canvas panel):
  text_position = suffix
  image_order   = raster
  source_tokens = NOT ESTABLISHED (connect an edit image to measure it)
measured for reference (the node reads these from the latent; nothing to set):
  vae_downscale = 16
---- or, equivalently, in moss_regional_lora/layout_config.py ----
TEXT_POSITION = 'suffix'
IMAGE_ORDER = 'raster'
SOURCE_TOKENS = None  # NOT ESTABLISHED: connect an edit image"""


def test_parse_layout_report():
    assert parse_layout_report(REPORT) == {"text_position": "suffix", "image_order": "raster", "source_tokens": "none"}


def test_parse_layout_report_takes_a_measured_source_position():
    text = REPORT.replace("source_tokens = NOT ESTABLISHED (connect an edit image to measure it)",
                          "source_tokens = after_image")
    assert parse_layout_report(text)["source_tokens"] == "after_image"


def test_parse_layout_report_refuses_missing_values():
    with pytest.raises(ValueError, match="text_position"):
        parse_layout_report("ERROR: no transformer blocks found")
    with pytest.raises(ValueError, match="image_order"):
        parse_layout_report(REPORT.replace("image_order   = raster", "image_order   = NOT ESTABLISHED (x)"))


def test_settings_roundtrip(tmp_path):
    assert load_settings(tmp_path) == {} and layout(tmp_path) is None
    (tmp_path / "_settings.json").write_text("not json")
    assert load_settings(tmp_path) == {}
    values = dict(zip(LAYOUT_KEYS, ("suffix", "raster", "none")))
    save_settings(tmp_path, {"layout": values, "layout_comfy": "0.47.3"})
    assert layout(tmp_path) == values and load_settings(tmp_path)["layout_comfy"] == "0.47.3"
    save_settings(tmp_path, {"layout": {"text_position": "suffix"}})
    assert layout(tmp_path) is None  # incomplete: measure again


def _moss_files(tmp_path):
    for f in ("dm/hassakuMoss2.safetensors", "te/qwen3.5_9b_int8_convrot.safetensors", "vae/flux2-vae.safetensors"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    return {"diffusion_models": [str(tmp_path / "dm")], "text_encoders": [str(tmp_path / "te")],
            "vae": [str(tmp_path / "vae")]}


def test_check_moss(tmp_path):
    from chargen.settings import check_moss
    folders = _moss_files(tmp_path)
    info = _info("hassakuMoss2.safetensors")
    save_settings(tmp_path, {"layout": dict(zip(LAYOUT_KEYS, ("suffix", "raster", "none"))), "layout_comfy": "0.47.3"})
    assert check_moss(info, folders, tmp_path, "0.47.3") == ([], [])
    problems, warnings = check_moss(_info("hassakuMoss2.safetensors", node=False), {}, tmp_path / "none", "0.48.0")
    assert any("MossRegionalLora" in p and "c4d74f6" in p for p in problems)
    assert any("qwen3.5_9b_int8_convrot" in p and "flux2-vae" in p for p in problems) and warnings == []
    problems, _ = check_moss(info, folders, tmp_path / "none", "0.48.0")
    assert any("discover-layout" in p for p in problems)
    _, warnings = check_moss(info, folders, tmp_path, "0.48.0")
    assert warnings and "0.47.3" in warnings[0] and "discover-layout" in warnings[0]


def test_discover_layout_stores_the_values(tmp_path, monkeypatch, capsys):
    from chargen import cli
    from chargen.comfy import JobResult
    from tests.test_spike import FIXTURE_WORKFLOWS
    ran = []

    class Comfy:
        def __init__(self, url):
            pass

        def ping(self):
            return True

        def version(self):
            return "0.47.3"

        def run(self, wf):
            ran.append(wf)
            res = JobResult()
            res.texts["OUT_REPORT"] = [REPORT]
            return res
    monkeypatch.setattr(cli, "ComfyClient", Comfy)
    assert cli.main(["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "discover-layout"]) == 0
    assert layout(tmp_path / "p") == {"text_position": "suffix", "image_order": "raster", "source_tokens": "none"}
    assert load_settings(tmp_path / "p")["layout_comfy"] == "0.47.3"
    node = next(n for n in ran[0].values() if n["class_type"] == "MossLayoutDiscovery")
    assert node["_meta"]["title"] == "OUT_REPORT" and (node["inputs"]["width"], node["inputs"]["height"]) == (1344, 896)
    assert "suffix" in capsys.readouterr().out


def test_discover_layout_reports_a_failed_measurement(tmp_path, monkeypatch, capsys):
    from chargen import cli
    from chargen.comfy import JobResult
    from tests.test_spike import FIXTURE_WORKFLOWS

    class Comfy:
        def __init__(self, url):
            pass

        def ping(self):
            return True

        def version(self):
            return "0.47.3"

        def run(self, wf):
            res = JobResult()
            res.texts["OUT_REPORT"] = ["ERROR: no transformer blocks found"]
            return res
    monkeypatch.setattr(cli, "ComfyClient", Comfy)
    assert cli.main(["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "discover-layout"]) == 1
    out = capsys.readouterr().out
    assert "no transformer blocks" in out and layout(tmp_path / "p") is None



def _info(*unets, node=True):
    info = {"UNETLoader": {"input": {"required": {"unet_name": [list(unets)]}}}}
    return info | ({"MossRegionalLora": {}} if node else {})


def test_check_moss_takes_any_moss_model_comfyui_lists(tmp_path):
    from chargen.settings import check_moss
    folders = _moss_files(tmp_path)
    save_settings(tmp_path, {"layout": dict(zip(LAYOUT_KEYS, ("suffix", "raster", "none"))), "layout_comfy": "0.47.3"})
    assert check_moss(_info("moss\\moss_image_sft_int8_convrot.safetensors"), folders, tmp_path, "0.47.3") == ([], [])
    (tmp_path / "te" / "qwen3.5_9b_int8_convrot.safetensors").unlink()
    problems, _ = check_moss(_info("hassakuMoss2.safetensors"), folders, tmp_path, "0.47.3")
    assert len(problems) == 1 and "qwen3.5_9b_int8_convrot" in problems[0] and "flux2-vae" not in problems[0]


def test_check_moss_without_moss_is_one_warning(tmp_path):
    from chargen.settings import check_moss
    problems, warnings = check_moss(_info("anima-base-v1.0.safetensors", node=False), {}, tmp_path, "0.47.3")
    assert problems == [] and len(warnings) == 1 and "MOSS-Image is not set up" in warnings[0]


def test_check_moss_skips_the_layout_while_the_node_is_missing(tmp_path):
    from chargen.settings import check_moss
    problems, _ = check_moss(_info("hassakuMoss2.safetensors", node=False), _moss_files(tmp_path), tmp_path, "0.47.3")
    assert len(problems) == 1 and "MossRegionalLora" in problems[0]


def test_an_unknown_version_is_stored_and_warned_about(tmp_path):
    from chargen.settings import check_moss
    save_settings(tmp_path, {"layout": dict(zip(LAYOUT_KEYS, ("suffix", "raster", "none"))), "layout_comfy": "unknown"})
    _, warnings = check_moss(_info("hassakuMoss2.safetensors"), _moss_files(tmp_path), tmp_path, "0.47.3")
    assert warnings and "unknown" in warnings[0]


class _Comfy:
    """A ComfyUI for the CLI: run() and object_info() as given."""
    def __init__(self, url, run=None, info=None, version="0.47.3"):
        self._run, self._info, self._version = run, info, version

    def ping(self):
        return True

    def version(self):
        return self._version

    def run(self, wf):
        return self._run(wf)

    def object_info(self):
        return self._info()

    def folder_paths(self):
        return {}


def test_discover_layout_failure_stores_nothing(tmp_path, monkeypatch, capsys):
    from chargen import cli
    from chargen.comfy import ComfyError
    from tests.test_spike import FIXTURE_WORKFLOWS

    def boom(wf):
        raise ComfyError("node MossLayoutDiscovery does not exist")
    monkeypatch.setattr(cli, "ComfyClient", lambda url: _Comfy(url, run=boom))
    assert cli.main(["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "discover-layout"]) == 1
    assert "does not exist" in capsys.readouterr().out and load_settings(tmp_path / "p") == {}


def test_discover_layout_without_a_version_stores_unknown(tmp_path, monkeypatch):
    from chargen import cli
    from chargen.comfy import JobResult
    from tests.test_spike import FIXTURE_WORKFLOWS

    def report(wf):
        res = JobResult()
        res.texts["OUT_REPORT"] = [REPORT]
        return res
    monkeypatch.setattr(cli, "ComfyClient", lambda url: _Comfy(url, run=report, version=""))
    assert cli.main(["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "discover-layout"]) == 0
    assert load_settings(tmp_path / "p")["layout_comfy"] == "unknown"


def test_validate_prints_moss_problems_and_survives_a_dropped_comfyui(tmp_path, monkeypatch, capsys):
    from chargen import cli
    from chargen.comfy import ComfyError
    from tests.test_spike import FIXTURE_WORKFLOWS
    args = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "validate"]
    monkeypatch.setattr(cli, "ComfyClient", lambda url: _Comfy(url, info=lambda: {}))
    assert cli.main(args) == 1  # the other workflows' nodes are missing too
    assert "WARNING: MOSS-Image is not set up" in capsys.readouterr().out

    def dropped():
        raise ComfyError("ComfyUI unreachable")
    monkeypatch.setattr(cli, "ComfyClient", lambda url: _Comfy(url, info=dropped))
    assert cli.main(args) == 1
    assert "unreachable" in capsys.readouterr().out


def _depth_project(root):
    from chargen.store import ProjectStore
    from tests.conftest import png_bytes
    store = ProjectStore(root)
    store.create_concept("lift", "action", [("a.png", png_bytes()), ("b.png", png_bytes())])

    def on(p):
        from chargen.kinds.concept import rebuild_panels
        p.bible.people = 2
        p.bible.depth_panels = True
        rebuild_panels(p)
    store.update("lift", on)
    (root / "broken").mkdir()
    (root / "broken" / "project.json").write_text("{", encoding="utf-8")  # an unreadable project is skipped
    return store


def test_validate_checks_the_depth_models_only_when_a_project_uses_them(tmp_path, monkeypatch, capsys):
    from chargen import cli
    from tests.test_spike import FIXTURE_WORKFLOWS
    args = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "validate"]
    monkeypatch.setattr(cli, "ComfyClient", lambda url: _Comfy(url, info=lambda: {}))
    cli.main(args)
    assert "depth-guided panels" not in capsys.readouterr().out
    _depth_project(tmp_path / "p")
    cli.main(args)
    assert "PROBLEM: depth-guided panels need ComfyUI's LoadDA3Model node" in capsys.readouterr().out


def test_prepare_serve_adds_the_moss_check(store, pipeline, workflows, fake_comfy):
    from chargen.cli import prepare_serve
    from chargen.comfy import ComfyError
    assert any(p.startswith("warning: MOSS-Image is not set up")
               for p in prepare_serve(store, fake_comfy, workflows, pipeline))

    def down():
        raise ComfyError("gone")
    fake_comfy.folder_paths = down
    assert any("could not check the MOSS-Image setup" in p for p in prepare_serve(store, fake_comfy, workflows, pipeline))


def test_prepare_serve_checks_the_depth_models_when_a_project_uses_them(store, pipeline, workflows, fake_comfy):
    from chargen.cli import prepare_serve
    assert not any("depth-guided" in p for p in prepare_serve(store, fake_comfy, workflows, pipeline))
    _depth_project(store.root)
    assert any("depth-guided panels need ComfyUI's ModelPatchLoader node" in p
               for p in prepare_serve(store, fake_comfy, workflows, pipeline))


def test_depth_on_without_a_view_panel_needs_no_depth_models(tmp_path):
    # ticked on a 2-person action, then lowered to 1 person: no panel is drawn under the ControlNet (Batch C review)
    from chargen.cli import _uses_depth_panels
    from chargen.kinds.concept import rebuild_panels
    store = _depth_project(tmp_path)
    assert _uses_depth_panels(store)

    def one(p):
        p.bible.people = 1
        rebuild_panels(p)
    store.update("lift", one)
    assert store.load("lift").bible.depth_panels and not _uses_depth_panels(store)


def test_prepare_serve_checks_the_sheet_graph_takes_the_controlnet(store, pipeline, workflows, fake_comfy):
    # a custom sheet.json the ControlNet cannot patch fails at startup, not at every depth panel render
    from chargen.cli import prepare_serve
    workflows.sheet["99"] = {"class_type": "VAELoader", "inputs": {"vae_name": "x.safetensors"}}
    assert not any("ControlNet" in p for p in prepare_serve(store, fake_comfy, workflows, pipeline))
    _depth_project(store.root)
    assert any(p.startswith("sheet.json: a ControlNet needs exactly one")
               for p in prepare_serve(store, fake_comfy, workflows, pipeline))


def test_validate_checks_the_sheet_graph_takes_the_controlnet(tmp_path, monkeypatch, capsys):
    import json
    import shutil
    from chargen import cli
    from tests.test_spike import FIXTURE_WORKFLOWS
    wfs = tmp_path / "wf"
    shutil.copytree(FIXTURE_WORKFLOWS, wfs)
    sheet = json.loads((wfs / "sheet.json").read_text(encoding="utf-8"))
    sheet["99"] = {"class_type": "VAELoader", "inputs": {"vae_name": "x.safetensors"}}
    (wfs / "sheet.json").write_text(json.dumps(sheet), encoding="utf-8")
    _depth_project(tmp_path / "p")
    monkeypatch.setattr(cli, "ComfyClient", lambda url: _Comfy(url, info=lambda: {}))
    assert cli.main(["--workflows", str(wfs), "--projects", str(tmp_path / "p"), "validate"]) == 1
    assert "PROBLEM: sheet.json: a ControlNet needs exactly one" in capsys.readouterr().out


def test_civitai_key_comes_from_the_environment_or_the_env_file(tmp_path, monkeypatch):
    from chargen.settings import civitai_key
    root = tmp_path / "projects"
    assert civitai_key(root) is None
    (tmp_path / ".env").write_text('# keys\nOTHER=1\nexport CIVITAI_API_KEY = "abc"  \n', encoding="utf-8")
    assert civitai_key(root) == "abc"
    (tmp_path / ".env").write_text("CIVITAI_API_KEY=\n", encoding="utf-8")
    assert civitai_key(root) is None
    monkeypatch.setenv("CIVITAI_API_KEY", "from-env")
    assert civitai_key(root) == "from-env"
