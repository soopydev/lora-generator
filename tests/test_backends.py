import pytest

from chargen import backends


def test_backend_from_model_name():
    assert backends.for_model("anima-base-v1.0.safetensors").key == "anima"
    assert backends.for_model("hassakuAnima_v13.safetensors").key == "anima"
    assert backends.for_model("flux1-dev.safetensors") is None


def test_moss_backend_from_model_name():
    assert backends.for_model("hassakuMoss2.safetensors").key == "moss"
    assert backends.for_model("moss_image_base_int8_convrot.safetensors").key == "moss"
    assert backends.for_model(r"sub\MOSS-thing.safetensors").key == "moss"
    assert backends.for_model("anima_moss.safetensors").key == "anima"  # Anima is checked first
    assert backends.get("moss").template == "moss_test"
    assert not backends.get("moss").converts and backends.get("moss").regions


def test_backend_by_key():
    assert backends.get("anima").template == "test"
    assert backends.get("anima").converts and not backends.get("anima").regions
    with pytest.raises(KeyError):
        backends.get("flux")


def test_a_folder_names_the_backend_when_the_file_name_does_not():
    assert backends.for_model(r"Anima\custom_v2.safetensors").key == "anima"
    assert backends.for_model("anima/flux1-dev.safetensors").key == "anima"
    assert backends.for_model("other/flux1-dev.safetensors") is None


def test_moss_training_models(tmp_path):
    for f in ("dm/hassakuMoss2.safetensors", "clip/qwen3.5_9b_int8_convrot.safetensors", "vae/flux2-vae.safetensors"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    folders = {"diffusion_models": [str(tmp_path / "dm")], "text_encoders": [str(tmp_path / "te"), str(tmp_path / "clip")],
               "vae": [str(tmp_path / "vae")]}
    moss = backends.get("moss")
    found = moss.training_models(folders, "hassakuMoss2.safetensors")
    assert found == {"DIT": tmp_path / "dm" / "hassakuMoss2.safetensors",
                     "TE": tmp_path / "clip" / "qwen3.5_9b_int8_convrot.safetensors",
                     "VAE": tmp_path / "vae" / "flux2-vae.safetensors"}
    assert moss.training_models(folders, "missing.safetensors")["DIT"] is None
    assert moss.training_models(folders, "")["DIT"] is None
    assert moss.training_models({}, "hassakuMoss2.safetensors") == {"DIT": None, "TE": None, "VAE": None}


def test_moss_training_finds_a_model_in_a_subfolder(tmp_path):
    (tmp_path / "dm" / "moss").mkdir(parents=True)
    (tmp_path / "dm" / "moss" / "hassakuMoss2.safetensors").write_bytes(b"x")
    found = backends.get("moss").training_models({"diffusion_models": [str(tmp_path / "dm")]},
                                                 "moss\hassakuMoss2.safetensors")
    assert found["DIT"] == tmp_path / "dm" / "moss" / "hassakuMoss2.safetensors"
