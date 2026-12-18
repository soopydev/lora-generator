"""Test images of LoRAs: what is drawn, what is kept, and what the chat makes of it."""
import json
from dataclasses import replace

import pytest

from chargen.comfy import ComfyError, JobFailed
from chargen.errors import PipelineError
from chargen.design_chat import MAX_LINE, _line
from chargen.lora_catalog import SORT_KEY, Correction, Own, build, entry_id, search
from chargen.designer import TEST_STOP
from chargen.lora_tests import FILE_RE, LoraTest, plain_name
from chargen.workflow import find_node
from tests.conftest import manage
from tests.test_designer import ANIMA, HAT, HOOD, WAI, designer, loaded, renders, root  # noqa: F401

PLAIN, WITH = "1girl, solo, smile, white background", "1girl, solo, white background, red_hood, cape, smirk"


@pytest.fixture
def tagger(pipeline, monkeypatch):
    """What the tagger reads, image after image."""
    reads = []
    monkeypatch.setattr(pipeline, "_read_tags", lambda uploaded: reads.pop(0) if reads else WITH)
    return reads


@pytest.fixture
def catalog(designer):  # noqa: F811
    return designer.pipeline.catalog


def run(designer, *files):  # noqa: F811
    for f in files:
        designer.test_lora(SORT_KEY, entry_id(f))
    return [designer.pipeline.catalog.get(entry_id(f)) for f in files]


def text(wf, title, key):
    return wf[find_node(wf, title)]["inputs"][key]


def on_disk(catalog):
    return {p.name for p in catalog.tests.dir.glob("*")} if catalog.tests.dir.is_dir() else set()


def test_with_and_without(designer, catalog, tagger, fake_comfy):  # noqa: F811
    fake_comfy.metadata = {HOOD: {"ss_tag_frequency": json.dumps({"a": {"red hood": 9, "cape": 5}})}}
    tagger[:] = [PLAIN, WITH]
    (e,) = run(designer, HOOD)
    t = e.test
    without, with_ = renders(fake_comfy)
    assert loaded(without) == [] and loaded(with_) == [(HOOD, 0.8)]
    assert all(text(without, n, k) == text(with_, n, k) for n, k in (("IN_PROMPT", "text"), ("IN_SEED", "seed"), ("IN_CHECKPOINT", "ckpt_name")))
    assert "redhood" in t.prompt and "full body, standing" in t.prompt and t.checkpoint == WAI
    assert (t.added, t.missing, t.error) == (["red hood", "cape", "smirk"], ["smile"], None)
    assert e.tested and not e.outdated and e.shows == ("red hood", "cape")  # a smirk is not what it was trained on
    assert on_disk(catalog) == {t.image, t.plain} and all(FILE_RE.fullmatch(n) for n in on_disk(catalog))
    assert designer.pipeline.catalog.tests.saved().plain == {t.plain: ["1girl", "solo", "smile", "white background"]}


def test_the_image_without_is_shared(designer, catalog, tagger, fake_comfy, root):  # noqa: F811
    other = "other.safetensors"
    fake_comfy.loras.append(other)
    manage(root, other, model_name="Other", civitai={"trainedWords": ["redhood"]})
    catalog.entries(fresh=True)
    entries = [catalog.get(entry_id(f)) for f in (HOOD, other, HAT)]
    assert designer.test_images(entries, designer.checkpoints()) == 5
    a, b = run(designer, HOOD, other)
    assert a.test.plain == b.test.plain and len(renders(fake_comfy)) == 3
    assert designer.test_images([catalog.get(entry_id(HAT))], designer.checkpoints()) == 2
    (c,) = run(designer, HAT)
    assert c.test.checkpoint == ANIMA and "bighat" in c.test.prompt


def test_tested_again(designer, catalog, tagger):  # noqa: F811
    (a,) = run(designer, HOOD)
    (b,) = run(designer, HOOD)
    assert (a.test.seed, b.test.seed) == (1, 2) and on_disk(catalog) == {b.test.image, b.test.plain}  # the old ones are gone
    catalog.correct(a.id, Correction(strength=0.5, trigger="hood girl"))
    e = catalog.get(a.id)
    assert e.outdated and e.shows == () and e.tested
    (c,) = run(designer, HOOD)
    assert (c.test.seed, c.test.strength, c.outdated) == (1, 0.5, False) and "hood girl" in c.test.prompt


@pytest.mark.parametrize("type_, tags, wanted, never", [
    ("outfit", {"1girl": 9}, "1girl, solo, redhood, full body, standing", "1boy"),
    ("character", {"1boy": 9, "1girl": 1}, "1boy, solo, redhood, full body, standing", "1girl"),
    ("pose", {"1girl": 9}, "1girl, solo, redhood, full body, simple background", "standing"),
    ("action", {"1girl": 9, "1boy": 8}, "1girl, redhood, 1boy, full body", "solo"),
    ("background", {"1girl": 9, "1boy": 8}, "1girl, solo, redhood, full body, standing", "background")])
def test_the_picture_leaves_room_for_the_lora(designer, catalog, fake_comfy, type_, tags, wanted, never):  # noqa: F811
    fake_comfy.metadata = {HOOD: {"ss_tag_frequency": json.dumps({"a": tags})}}
    catalog.entries(fresh=True)
    catalog.correct(entry_id(HOOD), Correction(type=type_))
    prompt = designer.test_plan(catalog.get(entry_id(HOOD)), designer.checkpoints()).prompt
    assert wanted in prompt and never not in prompt


# ---------- adults only ----------
def test_an_adult_lora(designer, catalog, tagger, root):  # noqa: F811
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["redhood"], "model": {"nsfw": True}})
    (e,) = run(designer, HOOD)
    assert e.test.adult and ", nsfw" in e.test.prompt and "child" in e.test.negative
    image = e.test.image
    for reads in ([PLAIN, "1girl, child"], ["1girl, loli", WITH]):  # with it, without it
        tagger[:] = reads
        (e,) = run(designer, HOOD)
        assert "reads as a minor" in e.test.error and e.test.image == image and on_disk(catalog) == {image, e.test.plain}


def test_a_lora_nobody_knows_counts_as_adult(designer, catalog, tagger, fake_comfy):  # noqa: F811
    fake_comfy.loras.append("odd.safetensors")
    fake_comfy.metadata = {"odd.safetensors": {"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"}}
    tagger[:] = [PLAIN, "1girl, child"]
    (e,) = run(designer, "odd.safetensors")
    assert "reads as a minor" in e.test.error and not e.tested and on_disk(catalog) == set()


def test_a_shared_image_that_reads_as_a_minor_is_not_used_for_a_lora_nobody_knows(designer, catalog, tagger, root, fake_comfy):  # noqa: F811
    odd = "odd.safetensors"
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["cape"]})
    fake_comfy.loras.append(odd)
    fake_comfy.metadata = {odd: {"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"}}
    catalog.entries(fresh=True)
    catalog.correct(entry_id(odd), Correction(trigger="cape"))
    tagger[:] = ["1girl, child", WITH, WITH]
    a, b = run(designer, HOOD, odd)
    assert a.tested and not a.test.adult  # nothing adult about it
    assert "reads as a minor" in b.test.error and not b.tested and len(renders(fake_comfy)) == 2


def test_one_that_is_never_offered_is_not_tested(designer, catalog, tagger, root, fake_comfy):  # noqa: F811
    manage(root, HOOD, model_name="Red hood child", civitai={"model": {"nsfw": True}})
    (e,) = run(designer, HOOD)
    catalog.correct(entry_id(HAT), Correction(hidden=True))
    (h,) = run(designer, HAT)
    designer.test_lora(SORT_KEY, "gone")
    assert e.minors and e.test is None and h.test is None and renders(fake_comfy) == []


# ---------- what goes wrong ----------
def test_a_failure_is_noted_and_keeps_the_images_before(designer, catalog, tagger, fake_comfy, monkeypatch):  # noqa: F811
    (a,) = run(designer, HOOD)
    fake_comfy.fail = True
    (b,) = run(designer, HOOD)
    assert "boom" in b.test.error and b.test.image == a.test.image and b.tested
    (h,) = run(designer, HAT)
    assert h.test.error and not h.tested and catalog.to_test(h)
    fake_comfy.fail = False
    with monkeypatch.context() as m:
        m.setattr(designer.pipeline, "_read_tags", lambda u: 1 / 0)
        (h,) = run(designer, HAT)
        assert "division" in h.test.error
    assert run(designer, HAT)[0].test.error is None


def test_a_cancelled_one_leaves_nothing(designer, catalog, tagger, fake_comfy):  # noqa: F811
    fake_comfy.fail = JobFailed("cancelled")
    with pytest.raises(JobFailed):
        run(designer, HOOD)
    assert catalog.get(entry_id(HOOD)).test is None


def test_the_file_of_the_lora_is_gone(designer, catalog, tagger, monkeypatch):  # noqa: F811
    monkeypatch.setattr(designer, "_files", lambda loras, there: ([], ["drawn without LoRA x: gone"]))
    assert "gone" in run(designer, HOOD)[0].test.error


def test_a_damaged_file_costs_only_the_images(designer, catalog, tagger):  # noqa: F811
    run(designer, HOOD)
    catalog.tests.file.write_text("{", encoding="utf-8")
    assert catalog.get(entry_id(HOOD)).test is None
    assert run(designer, HOOD)[0].tested


def test_the_file_is_read_again_when_it_changed(designer, catalog, tagger):  # noqa: F811
    run(designer, HOOD)
    first = catalog.tests.saved()
    assert catalog.tests.saved() is first
    run(designer, HAT)
    assert catalog.tests.saved() is not first and len(catalog.tests.saved().tests) == 2


# ---------- who reads it ----------
def entry(added, tags=("cape", "gold trim", "boots", "belt", "gloves", "hat"), **test):
    """An own LoRA, tested with its settings."""
    o = Own(project="P", type="outfit", trigger="", strength=1.0, adult=False, tags=tuple(tags), version="r/final")
    t = LoraTest(image="t.png", added=list(added), strength=1.0, version="r/final", kind="design") .model_copy(update=test)
    return build({}, {}, {}, [o], {"project:P": t})[0]


def test_search_and_chat_know_what_a_test_showed():
    e = entry(["cape", "gold trim", "boots", "belt", "gloves", "hat", "smirk"])
    assert e.shows == ("cape", "gold trim", "boots", "belt", "gloves", "hat")  # a smirk is chance
    other, third = build({}, {}, {}, [Own(project=n, type="outfit", trigger="", strength=1.0, adult=False, tags=t)
                                      for n, t in (("Q", ("gold trim",)), ("R", ()))])
    assert search([other, e, third], ["gold trim"]) == [e, other]  # what a test showed counts more than what it was trained on
    assert _line(1, None, e).endswith("In a test image it added: cape, gold trim, boots, belt, gloves")
    for no in (entry(["cape"], strength=0.5), entry(["cape"], version="r/000004"), entry(["cape"], kind="image"),
               entry(["cape"], adult=True), entry(["child", "smirk"], tags=("child",))):
        assert no.shows == () and "test image" not in _line(1, None, no)


def test_the_test_fits_beside_the_description():
    e = entry(["cape", "gold trim", "boots", "belt", "gloves"])
    for summary in ("A short one.", "x" * 150, "x" * 400):
        line = _line(1, None, replace(e, summary=summary))
        assert len(line) <= MAX_LINE and "In a test image it added: cape" in line
        assert summary[:min(len(summary), 89)] in line


def test_what_most_loras_learned_says_nothing(designer, catalog, fake_comfy, root):  # noqa: F811
    files = [f"l{i}.safetensors" for i in range(10)]
    fake_comfy.loras = [*fake_comfy.loras, *files]
    fake_comfy.metadata = {f: {"ss_tag_frequency": json.dumps({"a": {"breasts": 9, "long hair": 9, f"thing {f}": 9}})}
                           for f in [HOOD, *files]}
    designer.pipeline.__dict__.pop("_loras", None)
    catalog.entries(fresh=True)
    e = catalog.get(entry_id(HOOD))
    t = LoraTest(image="t.png", added=["breasts", f"thing {HOOD}", "long hair"], strength=0.8, trigger=e.trigger, kind="design")
    catalog.tests.keep(HOOD, t, [])
    assert catalog.get(entry_id(HOOD)).shows == (f"thing {HOOD}",)


def test_the_same_question_has_the_same_file():
    assert plain_name("a", "b", "c", 1) == plain_name("a", "b", "c", 1) != plain_name("a", "b", "c", 2)


# ---------- review of batch E ----------
def test_a_test_from_before_it_was_known_as_adult(designer, catalog, tagger, root):  # noqa: F811
    tagger[:] = ["1girl, child", WITH]
    (e,) = run(designer, HOOD)
    assert e.tested and e.test.minor == ["child"] and not e.test.adult
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["redhood"], "model": {"nsfw": True}})
    e = catalog.entries(fresh=True) and catalog.get(entry_id(HOOD))
    assert not e.tested and "read as a minor" in e.test.error and on_disk(catalog) == set() and catalog.to_test(e)


def test_known_as_adult_since_makes_a_test_outdated(designer, catalog, tagger, root):  # noqa: F811
    (e,) = run(designer, HOOD)
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["redhood"], "model": {"nsfw": True}})
    catalog.entries(fresh=True)
    e = catalog.get(entry_id(HOOD))
    assert e.outdated and e.shows == () and catalog.to_test(e)


def test_a_refused_picture_is_not_drawn_again(designer, catalog, tagger, root, fake_comfy):  # noqa: F811
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["redhood"], "model": {"nsfw": True}})
    tagger[:] = [PLAIN, "1girl, child"]
    (e,) = run(designer, HOOD)
    assert e.test.tried == 1
    tagger[:] = ["1girl, child"]  # this time the picture without it
    (e,) = run(designer, HOOD)
    assert e.test.tried == 2 and catalog.tests.saved().bad == [plain_name(*(text(renders(fake_comfy)[-1], n, k) for n, k in (
        ("IN_CHECKPOINT", "ckpt_name"), ("IN_PROMPT", "text"), ("IN_NEGATIVE", "text"))), 2)]
    (e,) = run(designer, HOOD)
    assert e.tested and e.test.seed == 3 and [text(w, "IN_SEED", "seed") for w in renders(fake_comfy)] == [1, 1, 2, 3, 3]


def test_an_own_lora(designer, catalog, tagger, pipeline, monkeypatch):  # noqa: F811
    from chargen.lora_catalog import Own
    own = [Own(project="Leo", type="character", trigger="leochr", strength=1.0, adult=False, tags=("red hair",), version="r1/final",
               people=("1boy",)), Own(project="Pair", type="action", trigger="pairact", strength=1.0, adult=False, tags=(),
                                     version="r1/final", people=("1girl", "1boy"))]
    monkeypatch.setattr(catalog, "_own", lambda: own)
    leo, pair = (catalog.get(entry_id(f"project:{n}")) for n in ("Leo", "Pair"))
    assert "1boy, solo, leochr" in designer.test_plan(leo, designer.checkpoints()).prompt
    assert "1girl, pairact, 1boy, full body" in designer.test_plan(pair, designer.checkpoints()).prompt
    catalog.tests.keep(leo.file, LoraTest(image="t.png", strength=1.0, trigger="leochr", version="r1/final", kind="design"), [])
    assert not catalog.get(leo.id).outdated
    own[0] = replace(own[0], version="r2/final")  # trained again
    assert catalog.get(leo.id).outdated


def test_tests_of_loras_that_are_gone_are_forgotten(designer, catalog, tagger, fake_comfy):  # noqa: F811
    run(designer, HOOD, HAT)
    catalog.tests.keep("project:Gone", LoraTest(image="t.png", plain="p.png"), [])
    fake_comfy.loras = [HAT]
    run(designer, HAT)
    assert set(catalog.tests.saved().tests) == {HAT}


def test_the_same_failure_stops_the_tests(designer, catalog, tagger, fake_comfy, root):  # noqa: F811
    files = [f"l{i}.safetensors" for i in range(5)]
    fake_comfy.loras = [*fake_comfy.loras, *files]
    for f in files:
        manage(root, f, model_name=f, civitai={"trainedWords": ["x"]})
    fake_comfy.fail = True
    tests = run(designer, *files)
    assert [bool(e.test) for e in tests] == [True] * TEST_STOP + [False] * (5 - TEST_STOP)
    assert "failed the same way" in designer.tests_stopped and "boom" in designer.tests_stopped
    fake_comfy.fail = False
    designer.start_tests()
    assert run(designer, files[-1])[0].tested


def test_no_model_for_the_family(designer, catalog, tagger, fake_comfy):  # noqa: F811
    fake_comfy.unets = []
    (e,) = run(designer, HAT)
    assert "no model for Anima" in e.test.error and renders(fake_comfy) == []


def test_comfyui_back_again(designer, catalog, tagger, fake_comfy):  # noqa: F811
    catalog._down = designer._down = __import__("time").monotonic()  # a page found it down a moment ago
    designer.pipeline._unets = (__import__("time").monotonic(), {"anima": []})
    (e,) = run(designer, HAT)
    assert e.tested and e.test.checkpoint == ANIMA and not catalog.down and designer.checkpoints()["anima"] == [ANIMA]


def test_a_slider_is_tested_at_the_top_of_its_strengths(designer, catalog, root, tagger, fake_comfy):  # noqa: F811
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["redhood"]}, modelDescription="Usable weight: from -3 to 3")
    catalog.entries(fresh=True)
    (e,) = run(designer, HOOD)
    assert loaded(renders(fake_comfy)[-1]) == [(HOOD, 3.0)] and e.test.strength == 3.0 and not e.outdated
    catalog.correct(e.id, Correction(strength=1.5))
    assert designer.test_plan(catalog.get(e.id), designer.checkpoints()).design.loras[0].strength == 1.5


def test_sorted_after_the_test(designer, catalog, tagger):  # noqa: F811
    (e,) = run(designer, HOOD)
    catalog.correct(e.id, Correction(type="pose"))
    assert catalog.get(e.id).outdated


def test_several_people(designer, catalog, fake_comfy):  # noqa: F811
    fake_comfy.metadata = {HOOD: {"ss_tag_frequency": json.dumps({"a": {"2girls": 9, "yuri": 9}})}}
    designer.pipeline.__dict__.pop("_loras", None)
    catalog.entries(fresh=True)
    catalog.correct(entry_id(HOOD), Correction(type="action"))
    prompt = designer.test_plan(catalog.get(entry_id(HOOD)), designer.checkpoints()).prompt
    assert "2girls, full body" in prompt and "1girl" not in prompt and "solo" not in prompt


def test_the_job_reads_the_library_again(designer, catalog, tagger, root, fake_comfy, monkeypatch):  # noqa: F811
    catalog.entries()
    manage(root, HOOD, model_name="Red hood child", civitai={"model": {"nsfw": True}})  # never offered now
    assert run(designer, HOOD)[0].test is None and renders(fake_comfy) == []
    monkeypatch.setattr(designer.pipeline, "lora_infos", lambda: (_ for _ in ()).throw(ComfyError("down")))  # nothing is drawn
    with pytest.raises(PipelineError, match="cannot be read"):
        designer.test_lora(SORT_KEY, entry_id(HAT))
    assert renders(fake_comfy) == []


def test_the_guard_holds_for_an_own_adult_lora(designer, catalog, tagger, monkeypatch, fake_comfy):  # noqa: F811
    from chargen.errors import AdultsOnlyError
    from chargen.lora_catalog import Own
    monkeypatch.setattr(catalog, "_own", lambda: [Own(project="P", type="outfit", trigger="", strength=1.0, adult=True, tags=())])

    def minor(*a):
        raise AdultsOnlyError("P: the tagger read its dataset images as child")
    monkeypatch.setattr(designer.pipeline, "check_lora_project", minor)
    monkeypatch.setattr(designer.pipeline.store, "load", lambda name: None)
    (designer.pipeline.store.dir("P")).mkdir(parents=True, exist_ok=True)
    (designer.pipeline.store.dir("P") / "project.json").write_text("{}", encoding="utf-8")  # its time keeps the check
    (e,) = run(designer, "project:P")
    assert "dataset images as child" in e.test.error and renders(fake_comfy) == []


# ---------- check of the fixes ----------
def test_another_change_leaves_the_images_of_a_running_test(designer, catalog, tagger, monkeypatch):  # noqa: F811
    seen = []
    read = designer.pipeline._read_tags

    def meanwhile(uploaded):
        catalog.tests.forget([])  # a project is deleted, a page reads the catalog
        catalog.tests.fail("other.safetensors", "x")
        seen.append(sorted(on_disk(catalog)))
        return read(uploaded)
    monkeypatch.setattr(designer.pipeline, "_read_tags", meanwhile)
    (e,) = run(designer, HOOD)
    assert len(seen[-1]) == 2 and on_disk(catalog) == {e.test.image, e.test.plain}


def test_a_strength_with_a_rounding_error(designer, catalog, root, tagger):  # noqa: F811
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["redhood"]}, usage_tips=json.dumps({"strength": 0.5000000000000001}))
    catalog.entries(fresh=True)
    (e,) = run(designer, HOOD)
    assert e.test.strength == 0.5 and not e.outdated and not catalog.to_test(e)


def test_failures_that_differ_only_by_an_id_stop_the_tests(designer, catalog, tagger, fake_comfy, root, monkeypatch):  # noqa: F811
    from chargen.comfy import ComfyError
    files = [f"l{i}.safetensors" for i in range(4)]
    fake_comfy.loras = [*fake_comfy.loras, *files]
    for f in files:
        manage(root, f, model_name=f, civitai={"trainedWords": ["x"]})
    n = iter(range(100))
    monkeypatch.setattr(designer, "_draw", lambda *a, **k: (_ for _ in ()).throw(ComfyError(f"timed out waiting for ComfyUI job 9f{next(n)}a1b2c3d4")))
    run(designer, *files)
    assert designer.tests_stopped and len([f for f in files if catalog.get(entry_id(f)).test]) == TEST_STOP


def test_a_success_between_failures_keeps_the_tests_going(designer, catalog, tagger, fake_comfy, root):  # noqa: F811
    files = [f"l{i}.safetensors" for i in range(5)]
    fake_comfy.loras = [*fake_comfy.loras, *files]
    for f in files:
        manage(root, f, model_name=f, civitai={"trainedWords": ["x"]})
    for i, f in enumerate(files):
        fake_comfy.fail = i != 2
        run(designer, f)
    assert designer.tests_stopped is None


def test_a_bad_image_without_the_lora_is_skipped_by_the_others(designer, catalog, tagger, root, fake_comfy):  # noqa: F811
    other = "other.safetensors"
    fake_comfy.loras.append(other)
    for f in (HOOD, other):
        manage(root, f, model_name=f, civitai={"trainedWords": ["redhood"], "model": {"nsfw": True}})
    catalog.entries(fresh=True)
    tagger[:] = ["1girl, child"]
    run(designer, HOOD)
    assert designer.test_plan(catalog.get(entry_id(other)), designer.checkpoints()).seed == 2  # it never tried


def test_forgetting_keeps_the_seed_tried(designer, catalog, tagger, root):  # noqa: F811
    tagger[:] = ["1girl, child", WITH]
    run(designer, HOOD)
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["redhood"], "model": {"nsfw": True}})
    catalog.entries(fresh=True)
    e = catalog.get(entry_id(HOOD))
    assert e.test.tried == 1 and designer.test_plan(e, designer.checkpoints()).seed == 2


def test_a_lora_nobody_knows_for_a_moment_keeps_its_test(designer, catalog, tagger, root):  # noqa: F811
    tagger[:] = ["1girl, child", WITH]
    run(designer, HOOD)
    (root / "hood.metadata.json").unlink()  # LoRA Manager's data is away
    catalog.entries(fresh=True)
    assert catalog.get(entry_id(HOOD)).tested


def test_pruning_is_careful(designer, catalog, tagger, fake_comfy, root, monkeypatch):  # noqa: F811
    run(designer, HOOD, HAT)
    catalog.tests.keep("project:Gone", LoraTest(image="t0000000001.png"), [])
    designer.pipeline.store.dir("Kept").mkdir(parents=True)
    (designer.pipeline.store.dir("Kept") / "project.json").write_text("{}", encoding="utf-8")
    catalog.tests.keep("project:kept", LoraTest(image="t0000000002.png"), [])  # another case on disk
    fake_comfy.loras = [HAT]
    monkeypatch.setattr(catalog, "folders", [str(root), str(root / "away")])
    catalog.entries(fresh=True)
    catalog.folders = [str(root), str(root / "away")]
    catalog.prune_tests()
    assert len(catalog.tests.saved().tests) == 4  # a folder is away: nothing goes
    catalog.folders = [str(root)]
    catalog.prune_tests()
    assert set(catalog.tests.saved().tests) == {HAT, "project:kept"}
    catalog._read = ({}, {})
    catalog.prune_tests()  # ComfyUI lists nothing
    assert set(catalog.tests.saved().tests) == {HAT, "project:kept"}


def test_the_people_of_own_loras():
    from chargen.lora_catalog import own_people
    from chargen.models import CharacterBible, ConceptBible
    assert own_people(CharacterBible(subject="1boy")) == ("1boy",)
    got = {(g, n): own_people(ConceptBible(people=n, genders=g)) for g in ("women", "men", "both") for n in (1, 2, 3)}
    assert got == {("women", 1): ("1girl",), ("women", 2): ("2girls",), ("women", 3): ("3girls",), ("men", 1): ("1boy",),
                   ("men", 2): ("2boys",), ("men", 3): ("3boys",), ("both", 1): ("1girl",), ("both", 2): ("1girl", "1boy"),
                   ("both", 3): ("2girls", "1boy")}


def test_long_findings_give_way_to_the_description():
    e = entry(["gold trim " * 8, "cape"], tags=("gold trim " * 8, "cape"))
    line = _line(1, None, replace(e, summary="y" * 120))
    assert "y" * 89 in line and len(line) <= MAX_LINE and line.endswith("In a test image it added: cape")
