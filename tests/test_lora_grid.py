import json
import os
from pathlib import Path

import pytest

from chargen.lora_grid import QUALITY, Epoch, find_epochs, link_lora, pick_root, read_run, suggest_prompts
from chargen.models import Candidate, Project, Shot
from chargen.vocab import DEFAULT_ALT_OUTFITS


# ---------- suggested prompts ----------
def _project(**opts):
    p = Project(name="rika")
    p.bible.trigger, p.bible.subject = "rikachr", "1girl"
    for k, v in opts.items():
        setattr(p.options, k, v)
    # an approved dataset that used sitting + cafe a lot, never jumping / park
    p.shots = [Shot(id=f"s{i}", framing="full_body", angle="front", pose="sitting", expression="smile",
                    background="cafe", candidates=[Candidate(id="c", seed=0, status="done", path="shots/x.png")],
                    approved="c") for i in range(3)]
    return p


def test_six_prompts_with_trigger_except_the_bleed_check():
    prompts = suggest_prompts(_project())
    assert len(prompts) == 6
    assert all(p.startswith(QUALITY) for p in prompts)
    assert all("rikachr" in p for p in prompts[:5]) and "rikachr" not in prompts[5]
    assert prompts[5] == prompts[1].replace(", rikachr", "")  # bleed check = the "unseen" prompt minus trigger
    assert "white background" in prompts[0] and "night" in prompts[2]


def test_unseen_prompt_avoids_what_the_dataset_used():
    unseen = suggest_prompts(_project())[1]
    assert "sitting" not in unseen and "cafe" not in unseen and "standing" not in unseen


def test_outfit_swap_skips_outfits_already_trained():
    fixed = suggest_prompts(_project(outfit_mode="fixed"))[3]
    varied = suggest_prompts(_project(outfit_mode="varied", alt_outfits=DEFAULT_ALT_OUTFITS[:2]))[3]
    assert DEFAULT_ALT_OUTFITS[0] in fixed and DEFAULT_ALT_OUTFITS[2] in varied


def test_no_trigger_still_gives_prompts():
    p = _project()
    p.bible.trigger = ""
    assert len(suggest_prompts(p)) == 6


# ---------- run info and epochs ----------
def test_read_run_creates_a_legacy_run_file(tmp_path):
    (tmp_path / "rikachr.safetensors").write_bytes(b"")
    run = read_run(tmp_path, default_name="rikachr")
    assert run["name"] == "rikachr" and run["run_id"]
    assert json.loads((tmp_path / "run.json").read_text()) == run
    assert read_run(tmp_path, default_name="other") == run  # stable: the file wins over the trigger


def test_read_run_without_loras_is_none(tmp_path):
    assert read_run(tmp_path, default_name="x") is None
    assert read_run(tmp_path / "missing", default_name="x") is None


def test_runs_from_before_backends_read_as_anima(tmp_path):
    (tmp_path / "run.json").write_text('{"run_id": "r1", "name": "herochr"}')
    run = read_run(tmp_path, "herochr")
    assert (run["backend"], run["model"]) == ("anima", "")
    (tmp_path / "run.json").write_text('{"run_id": "r2", "name": "herochr", "backend": "moss", "model": "m"}')
    assert read_run(tmp_path, "herochr")["backend"] == "moss"
    (tmp_path / "run.json").unlink()
    (tmp_path / "herochr.safetensors").write_bytes(b"")
    assert read_run(tmp_path, "herochr")["backend"] == "anima"  # derived from the files: trained before run.json


def test_epochs_that_need_no_conversion_are_their_own_comfy_file(tmp_path):
    for f in ("herochr-000001.safetensors", "herochr.safetensors"):
        (tmp_path / f).write_bytes(b"x")
    eps = find_epochs(tmp_path, "herochr", converts=False)
    assert [e.key for e in eps] == ["000001", "final"] and all(e.comfy == e.raw for e in eps)


def test_find_epochs_orders_numbered_then_final(tmp_path):
    for f in ["rikachr-000004.safetensors", "rikachr-000002.safetensors", "rikachr.safetensors",
              "rikachr-000002_comfy.safetensors", "rikachr_comfy.safetensors", "other.safetensors"]:
        (tmp_path / f).write_bytes(b"")
    eps = find_epochs(tmp_path, "rikachr")
    assert [e.key for e in eps] == ["000002", "000004", "final"]
    assert [e.label for e in eps] == ["epoch 2", "epoch 4", "final"]
    assert eps[0] == Epoch("000002", "epoch 2", tmp_path / "rikachr-000002.safetensors",
                           tmp_path / "rikachr-000002_comfy.safetensors")


def test_find_epochs_accepts_a_converted_file_without_its_source(tmp_path):
    (tmp_path / "rikachr-000006_comfy.safetensors").write_bytes(b"")
    assert [e.key for e in find_epochs(tmp_path, "rikachr")] == ["000006"]


def test_find_epochs_missing_dir(tmp_path):
    assert find_epochs(tmp_path / "nope", "rikachr") == []


# ---------- linking into ComfyUI ----------
def test_link_lora_hardlinks_and_returns_the_comfy_name(tmp_path):
    src = tmp_path / "proj" / "x_comfy.safetensors"
    src.parent.mkdir()
    src.write_bytes(b"lora")
    root = tmp_path / "loras"
    name = link_lora(src, [str(root)], "Rika", "r1")
    assert name == os.path.join("chargen", "Rika", "r1", "x_comfy.safetensors")
    assert os.path.samefile(src, root / name)
    assert link_lora(src, [str(root)], "Rika", "r1") == name  # idempotent


def test_link_lora_removes_older_runs_of_the_project(tmp_path):
    src = tmp_path / "x_comfy.safetensors"
    src.write_bytes(b"lora")
    root = tmp_path / "loras"
    link_lora(src, [str(root)], "Rika", "r1")
    link_lora(src, [str(root)], "Rika", "r2")
    assert sorted(p.name for p in (root / "chargen" / "Rika").iterdir()) == ["r2"]


def test_link_lora_copies_when_hardlinks_fail(tmp_path, monkeypatch):
    src = tmp_path / "x_comfy.safetensors"
    src.write_bytes(b"lora")

    def no_link(*a):
        raise OSError("cross-device")
    monkeypatch.setattr(os, "link", no_link)
    name = link_lora(src, [str(tmp_path / "loras")], "Rika", "r1")
    assert (tmp_path / "loras" / name).read_bytes() == b"lora"
    assert link_lora(src, [str(tmp_path / "loras")], "Rika", "r1") == name  # the copy counts as current


def test_pick_root_prefers_a_folder_on_the_same_drive(tmp_path):
    other = "Q:\\nowhere" if not str(tmp_path).upper().startswith("Q:") else "R:\\nowhere"
    assert pick_root(tmp_path / "a.safetensors", [other, str(tmp_path / "loras")]) == tmp_path / "loras"
    assert pick_root(tmp_path / "a.safetensors", [other]) == Path(other)


def test_link_lora_needs_a_loras_folder(tmp_path):
    with pytest.raises(ValueError, match="loras folder"):
        link_lora(tmp_path / "x.safetensors", [], "Rika", "r1")


# ---------- workflow ----------
def test_grid_workflow_patching(workflows):
    from chargen.lora_grid import grid_workflow
    from chargen.workflow import find_node
    wf = grid_workflow(workflows.test, model="JANIMA_v10.safetensors", lora="chargen/R/r1/x.safetensors",
                       strength=0.8, prompt="1girl", negative="bad", seed=42)
    get = lambda t: wf[find_node(wf, t)]["inputs"]
    assert get("IN_MODEL")["unet_name"] == "JANIMA_v10.safetensors"
    assert (get("IN_LORA")["lora_name"], get("IN_LORA")["strength_model"]) == ("chargen/R/r1/x.safetensors", 0.8)
    assert get("IN_PROMPT")["text"] == "1girl" and get("IN_NEGATIVE")["text"] == "bad"
    assert (get("IN_LATENT")["width"], get("IN_LATENT")["height"]) == (832, 1216)
    assert get("IN_SEED")["seed"] == 42
    assert workflows.test[find_node(workflows.test, "IN_PROMPT")]["inputs"]["text"] == ""  # template untouched


# ---------- review fixes (Batch A) ----------
def test_trigger_is_used_verbatim_like_in_the_captions():
    from chargen.captions import build_tag_caption
    p = _project()
    p.bible.trigger = "rika_chr"
    prompts = suggest_prompts(p)
    caption = build_tag_caption(p.shots[0], p.bible, p.options)
    assert "rika_chr" in caption and all("rika_chr" in x for x in prompts[:5])
    assert "rika" not in prompts[5]  # the bleed check really has no trigger


def test_read_run_rejects_a_corrupt_file_and_infers_the_name_from_the_files(tmp_path):
    (tmp_path / "rikachr-000002.safetensors").write_bytes(b"")
    (tmp_path / "rikachr_comfy.safetensors").write_bytes(b"")
    for bad in ('{"run_id": ""}', '{"run_id": 5, "name": 5}', "{trunc"):
        (tmp_path / "run.json").write_text(bad)
        run = read_run(tmp_path, default_name="renamedchr")  # the trigger changed after training
        assert run["name"] == "rikachr" and isinstance(run["run_id"], str) and run["run_id"]
    assert read_run(tmp_path, default_name="x") == run  # written: stable from now on


def test_legacy_run_id_is_stable_without_the_file(tmp_path, monkeypatch):
    (tmp_path / "rikachr.safetensors").write_bytes(b"")
    first = read_run(tmp_path, default_name="rikachr")
    (tmp_path / "run.json").unlink()
    assert read_run(tmp_path, default_name="rikachr") == first


def test_read_run_with_several_unknown_names_gives_up(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"")
    (tmp_path / "b.safetensors").write_bytes(b"")
    assert read_run(tmp_path, default_name="c") is None and not (tmp_path / "run.json").exists()


def test_link_lora_replaces_an_outdated_link(tmp_path):
    src = tmp_path / "x_comfy.safetensors"
    src.write_bytes(b"new")
    dest = tmp_path / "loras" / "chargen" / "Rika" / "r1" / "x_comfy.safetensors"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"old content")
    link_lora(src, [str(tmp_path / "loras")], "Rika", "r1")
    assert dest.read_bytes() == b"new"


def test_link_lora_missing_source(tmp_path):
    with pytest.raises(OSError):
        link_lora(tmp_path / "gone.safetensors", [str(tmp_path / "loras")], "Rika", "r1")


def test_concept_suggestions_vary_the_subject_and_end_with_a_bleed_check():
    from chargen.lora_grid import QUALITY, suggest_concept_prompts
    from chargen.models import ConceptBible, Project
    p = Project(name="x", bible=ConceptBible(concept_type="outfit", trigger="serafukucpt"))
    rows = suggest_concept_prompts(p)
    assert len(rows) == 5 and all(r.startswith(QUALITY) for r in rows)
    assert all("serafukucpt" in r for r in rows[:4]) and "serafukucpt" not in rows[4]
    assert rows[0].startswith(QUALITY + ", 1girl, solo, serafukucpt, full body, standing")
    assert "1boy" in rows[1]  # an unusual subject: the other gender, another build
    assert rows[4] == rows[0].replace("serafukucpt, ", "")
    q = Project(name="y", bible=ConceptBible(concept_type="action", trigger="hug_cpt", people=2))
    first = suggest_concept_prompts(q)[0]
    assert first.startswith(QUALITY + ", 1boy, 1girl, hug_cpt, full body") and "standing" not in first


def test_concept_prompts_follow_the_gender_option():
    from chargen.lora_grid import suggest_concept_prompts
    from chargen.models import ConceptBible, Project
    men = suggest_concept_prompts(Project(name="m", bible=ConceptBible(trigger="suitcpt", genders="men")))
    assert all("1boy" in r and "1girl" not in r for r in men)
    women = suggest_concept_prompts(Project(name="w", bible=ConceptBible(trigger="suitcpt", genders="women")))
    assert all("1girl" in r and "1boy" not in r for r in women)
    both = suggest_concept_prompts(Project(name="b", bible=ConceptBible(trigger="suitcpt")))
    assert any("1boy" in r for r in both) and any("1girl" in r for r in both)


def test_group_prompts_follow_the_gender_option():
    from chargen.lora_grid import suggest_concept_prompts
    from chargen.models import ConceptBible, Project
    men = suggest_concept_prompts(Project(name="m", bible=ConceptBible(concept_type="action", people=2,
                                                                       trigger="hugcpt", genders="men")))
    def tags(rows):
        return {t.strip() for r in rows for t in r.split(",")}
    assert not {"1girl", "2girls", "1boy"} & tags(men) and "2boys" in men[0]
    women = suggest_concept_prompts(Project(name="w", bible=ConceptBible(concept_type="action", people=3,
                                                                         trigger="hugcpt", genders="women")))
    assert not {"1boy", "2boys", "1girl", "2girls"} & tags(women) and "3girls" in women[0]


def test_interaction_suggestions_with_a_cast_character():
    from chargen.lora_grid import QUALITY, suggest_concept_prompts
    from chargen.models import CastSlot, ConceptBible, Project
    b = ConceptBible(concept_type="action", people=2, trigger="xyzpiggyback",
                     slots=[CastSlot(), CastSlot(character="Rika", trigger="RikaChan", subject="1girl")])
    rows = suggest_concept_prompts(Project(name="x", bible=b))
    assert len(rows) == 7
    assert rows[5].startswith(QUALITY + ", 1boy, 1girl, xyzpiggyback, rikachan, full body")  # her doing it
    assert rows[6].startswith(QUALITY + ", 1girl, solo, rikachan, ") and "xyzpiggyback" not in rows[6]
    assert len(suggest_concept_prompts(Project(name="y", bible=b.model_copy(update={"slots": []})))) == 5


def test_pov_test_rows_all_say_pov():
    from chargen.lora_grid import QUALITY, suggest_concept_prompts
    from chargen.models import CastSlot, ConceptBible, Project
    b = ConceptBible(concept_type="action", camera="pov", trigger="paycpt", people=1, viewer=CastSlot(gender="1boy"),
                     viewer_body=[True, False])
    rows = suggest_concept_prompts(Project(name="x", bible=b))
    assert len(rows) == 5 and all(", pov, pov hands" in r for r in rows)
    assert rows[0].startswith(QUALITY + ", 1girl, 1boy, paycpt, pov, pov hands")  # the viewer's hands: no solo
    assert "2boys" in rows[1]  # the unusual subject is a man too
    assert "paycpt" not in rows[4] and rows[4] == rows[0].replace("paycpt, ", "")
    assert not any(f in " ".join(rows) for f in ("full body", "cowboy shot", "upper body", "solo"))
    nobody = suggest_concept_prompts(Project(name="y", bible=b.model_copy(update={"viewer_body": [False]})))
    assert nobody[0].startswith(QUALITY + ", 1girl, solo, paycpt, pov,") and "pov hands" not in " ".join(nobody)
    # a viewer of any gender: the one the project deals (as the captions count the dealt viewer)
    anyone = b.model_copy(update={"viewer": CastSlot(), "genders": "women"})
    assert suggest_concept_prompts(Project(name="z", bible=anyone))[0].startswith(QUALITY + ", 2girls, paycpt, pov")
    from chargen.models import Person, Shot
    shots = [Shot(id=f"s{i}", framing="full_body", angle="front", pose="action", expression="smile",
                  background="cafe", cast=[Person(gender="1girl")], viewer=Person(gender=g))
             for i, g in enumerate(["1boy", "1boy", "1girl"])]
    both = Project(name="w", bible=b.model_copy(update={"viewer": CastSlot(), "genders": "both", "views": ["front"],
                                                        "viewer_body": [True]}), shots=shots)
    from chargen.kinds.concept import rebuild_panels
    rebuild_panels(both)
    assert suggest_concept_prompts(both)[0].startswith(QUALITY + ", 1girl, 1boy, paycpt, pov")  # most viewers


def test_suggested_prompts_carry_the_projects_rating(store, project):
    from chargen.lora_grid import suggest_concept_prompts
    from chargen.rating import quality
    from tests.conftest import png_bytes
    store.update(project, lambda p: setattr(p, "rating", "explicit"))
    p = store.load(project)
    assert all(x.startswith(quality("explicit") + ", ") for x in suggest_prompts(p))
    store.create_concept("c", "outfit", [("a.png", png_bytes())])
    store.update("c", lambda p: setattr(p, "rating", "nsfw"))
    assert all(x.startswith(quality("nsfw") + ", ") for x in suggest_concept_prompts(store.load("c")))


def test_unlink_project_loras(tmp_path):
    from chargen.lora_grid import unlink_project_loras
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "chargen" / "rika" / "r1").mkdir(parents=True)
    (a / "chargen" / "rika" / "r1" / "x.safetensors").write_bytes(b"x")
    (a / "chargen" / "other").mkdir(parents=True)
    unlink_project_loras([str(a), str(b)], "rika")
    assert not (a / "chargen" / "rika").exists() and (a / "chargen" / "other").exists()
