"""The character designer's LoRA catalog: what each LoRA is, from LoRA Manager, its own file and the user."""
import json

import pytest

from chargen.comfy import ComfyError
from chargen.lora_catalog import (SORT_KEY, TYPES, CatalogError, Correction, Own, Saved, Sorted, build, entry_id, matches, offered,
                                  search, sort_question)
from chargen.basalt import BasaltError
from chargen.lora_manager import LmLora
from chargen.source_lora import read_lora
from tests.conftest import manage


def lm(file, base="Illustrious", **kw):
    data = dict(title="", tags=(), words=(), description="", prompts=(), strength=None, preview="",
                preview_time=0, nsfw_level=1, adult=False, favorite=False, excluded=False, minors=())
    return LmLora(file=file, base_model=base, **(data | kw))


def info(file, tags=None, arch="stable-diffusion-xl-v1-base/lora", **meta):
    data = {"ss_tag_frequency": json.dumps({"set": tags})} if tags else {}
    return read_lora(file, data | ({"modelspec.architecture": arch} if arch else {}) | meta)


def catalog(*loras, infos=(), saved=None, own=()):
    files = {i.file: i for i in infos} | {}
    for x in loras:
        files.setdefault(x.file, info(x.file))
    return build(files, {x.file: x for x in loras}, saved or {}, list(own))


def one(*loras, **kw):
    (e,) = catalog(*loras, **kw)
    return e


# ---------- entries ----------
@pytest.mark.parametrize("base, name, arch, family", [
    ("Illustrious", "a", "", "illustrious"), ("NoobAI", "a", "", "illustrious"), ("SDXL 1.0", "a", "", "illustrious"),
    ("Anima", "a", "", "anima"), ("Unknown", "a", "stable-diffusion-xl-v1-base/lora", "illustrious"),
    ("Unknown", "Anima\\a", "", "anima"), ("Unknown", "a", "", "")])
def test_family(base, name, arch, family):
    assert one(lm(name, base), infos=[info(name, arch=arch)]).family == family


@pytest.mark.parametrize("base, name, arch", [("Wan Video", "a", ""), ("Qwen", "Illustrious\\a", ""), ("Pony", "a", ""),
                                              ("Unknown", "moss_spike\\rikachr", "moss-image-base/lora"),
                                              ("Unknown", "a", "zimage"),
                                              ("Anima", "chargen\\Rika\\r1\\final", "")])
def test_loras_of_other_models_are_left_out(base, name, arch):
    assert catalog(lm(name, base), infos=[info(name, arch=arch)]) == []


def test_without_lora_manager_the_files_speak_for_themselves():
    entries = build({i.file: i for i in (info("Illustrious\\hood_v2.safetensors", {"redhood": 9, "red hood": 9, "1girl": 8}),
                                         info("chargen\\Rika\\r1\\final.safetensors"))}, {}, {}, [])
    (e,) = entries
    assert (e.title, e.trigger, e.family, e.strength, e.sorted_by) == ("hood_v2", "redhood", "illustrious", 0.8, "")


@pytest.mark.parametrize("words, trigger, more", [
    (["lowleo"], "lowleo", ()),
    (["acrosstable, 2girls, multiple girls, sitting, across table, side by side, table"], "acrosstable",
     ("sitting", "across table", "side by side", "table")),
    (["darkness (konosuba), long hair, green eyes, 1girl, ponytail"], "darkness (konosuba)",
     ("long hair", "green eyes", "ponytail")),
    (["<lora:hood:0.8> (redhood:1.2), red hood"], "redhood", ("red hood",)),
    (["from behind,"], "from behind", ()),          # only an ordinary tag: better than none
    (["choker, 1girl"], "choker", ()),
    (["solo", "redhood"], "redhood", ()),           # a line that names nothing
])
def test_trigger_from_the_trained_words(words, trigger, more):
    e = one(lm("a", words=tuple(words)))
    assert (e.trigger, e.more_tags) == (trigger, more)


def test_trigger_from_the_file_when_civitai_names_none():
    assert one(lm("a"), infos=[info("a", {"assprint on chair": 17, "1girl": 17})]).trigger == "assprint on chair"


@pytest.mark.parametrize("given, strength", [(None, 0.8), (0.65, 0.65), (5.0, 5.0), (-3.0, -3.0), (99.0, 10.0)])
def test_strength(given, strength):
    assert one(lm("a", strength=given)).strength == strength


def test_adult_also_by_the_training_tags():
    assert one(lm("a", adult=True)).adult
    assert one(lm("a"), infos=[info("a", {"1girl": 50, "sex": 20})]).adult
    assert not one(lm("a"), infos=[info("a", {"1girl": 50, "sex": 1})]).adult


def test_the_user_wins_over_the_ai():
    ai = Sorted(type="pose", summary="A pose.")
    e = one(lm("a", words=("aa",)), saved={"a": Saved(ai=ai)})
    assert (e.type, e.role, e.summary, e.sorted_by) == ("pose", "image", "A pose.", "ai")
    e = one(lm("a", words=("aa",)), saved={"a": Saved(ai=ai, user=Correction(type="outfit", trigger="bb", strength=0.5))})
    assert (e.type, e.role, e.summary, e.trigger, e.strength, e.sorted_by) == (
        "outfit", "design", "A pose.", "bb", 0.5, "user")


def test_an_unknown_file_gets_its_family_from_the_user():
    assert one(lm("a", "Unknown"), infos=[info("a", arch="")], saved={"a": Saved(user=Correction(family="anima"))}).family == "anima"


def test_hidden_and_excluded():
    (e,) = catalog(lm("a"), saved={"a": Saved(user=Correction(hidden=True))})
    assert e.hidden
    assert [x.file for x in catalog(lm("a"), lm("b", excluded=True))] == ["a"]


def test_own_loras():
    own = Own(project="Rika", type="character", trigger="rikachr", strength=0.9, adult=True, tags=("red hair",),
              image="/files/Rika/x.png")
    e = one(own=[own])
    assert (e.project, e.file, e.family, e.trigger, e.strength, e.type, e.role, e.adult, e.sorted_by) == (
        "Rika", "project:Rika", "anima", "rikachr", 0.9, "character", "design", True, "own")


def test_ids_do_not_depend_on_the_separator():
    assert entry_id("Anima\\a.safetensors") == entry_id("Anima/a.safetensors") != entry_id("a.safetensors")


# ---------- search ----------
@pytest.fixture
def shelf():
    return catalog(
        lm("goth.safetensors", title="Gothic dress", words=("gothdress",)),
        lm("dress.safetensors", title="Summer dresses", tags=("clothing",)),
        lm("choker.safetensors", title="Neck things"),
        lm("megumin.safetensors", title="Megumin", words=("megumin, short hair",)),
        lm("Anima\\megumin2.safetensors", "Anima", title="Megumin for Anima"),
        lm("pose.safetensors", title="Sitting on a throne"),
        infos=[info(f, t) for f, t in (("goth.safetensors", {"1girl": 50, "dress": 50, "black dress": 40}),
                                       ("choker.safetensors", {"1girl": 50, "choker": 45}),
                                       ("dress.safetensors", {"1girl": 50, "dress": 50}),
                                       ("pose.safetensors", {"1girl": 50, "dress": 5}))],
        saved={"pose.safetensors": Saved(ai=Sorted(type="pose", summary="The character sits on a throne."))})


def files(found):
    return [e.file.split(".")[0] for e in found]


def test_a_phrase_beats_its_words(shelf):
    assert files(search(shelf, ["gothic dress"]))[:2] == ["goth", "dress"]


def test_finds_training_tags_names_and_summaries(shelf):
    assert files(search(shelf, ["choker"])) == ["choker"]
    assert files(search(shelf, ["throne"])) == ["pose"]
    assert set(files(search(shelf, ["Megumin"]))) == {"megumin", "Anima\\megumin2"}
    assert files(search(shelf, ["megumin"], family="anima")) == ["Anima\\megumin2"]


def test_plurals_and_spelling(shelf):
    assert "goth" in files(search(shelf, ["black_dresses"]))


def test_where_a_word_stands_counts():
    shelf = catalog(lm("a", title="Throne"), lm("b", title="B", words=("bb",)), lm("c", title="C", tags=("throne",)), lm("d"), lm("e"), lm("f"),
                    infos=[info("b", {"1girl": 9, "throne": 9})], saved={"d": Saved(ai=Sorted(type="pose", summary="On a throne."))})
    assert files(search(shelf, ["throne"])) == ["a", "d", "c", "b"]


def test_a_phrase_counts_more_than_its_words_apart():
    shelf = catalog(lm("a", title="Dress with a red hat"), lm("b", title="Red dress"), lm("c"), lm("d"))
    assert files(search(shelf, ["red dress"])) == ["b", "a"]


def test_a_rare_word_counts_more_than_a_common_one():
    shelf = catalog(lm("a", title="Dress"), lm("b", title="Dress"), lm("c", title="Dress"), lm("d", title="Veil"), lm("e"))
    assert files(search(shelf, ["dress", "veil"]))[0] == "d"


def test_a_name_is_found_in_the_smallest_library():
    assert files(search(catalog(lm("a", title="Red hat")), ["hat"])) == ["a"]


def test_words_everything_has_find_nothing_by_themselves():
    everyone = catalog(*(lm(f"{i}") for i in range(4)), infos=[info(f"{i}", {"1girl": 9}) for i in range(4)])
    assert search(everyone, ["1girl"]) == []


def test_wanted_types_first_but_not_only():
    shelf = catalog(lm("a", title="Red dress"), lm("b", title="Dress"), lm("c", title="Nothing"), lm("d"), lm("e"),
                    infos=[info("c", {"1girl": 90, "dress": 9})],
                    saved={f: Saved(ai=Sorted(type=t)) for f, t in (("a", "style"), ("b", "outfit"), ("c", "outfit"))})
    assert files(search(shelf, ["dress"])) == ["a", "b", "c"]
    assert files(search(shelf, ["dress"], types=["outfit"])) == ["b", "a", "c"]  # a weak match does not hide a name


def test_favourites_win_a_tie():
    shelf = catalog(lm("a", title="Red hat"), lm("b", title="Red hat", favorite=True), lm("c", title="Blue"))
    assert files(search(shelf, ["red hat"])) == ["b", "a"]


def test_limit_no_match_hidden_and_unknown_family(shelf):
    assert len(search(shelf, ["dress", "megumin"], limit=2)) == 2
    assert search(shelf, ["spaceship"]) == [] and search(shelf, []) == [] and search(shelf, ["  "]) == []
    lost = catalog(lm("x", "Unknown", title="Red hat"), lm("y", title="Red hat"), lm("z", title="Blue"),
                   infos=[info("x", arch="")], saved={"y": Saved(user=Correction(hidden=True))})
    assert search(lost, ["red hat"]) == []


# ---------- the catalog of a running chargen ----------
@pytest.fixture
def root(tmp_path, fake_comfy):
    """ComfyUI's LoRA folder, with two LoRAs LoRA Manager knows."""
    root = tmp_path / "loras"
    fake_comfy.folders = {"loras": [str(root)]}
    fake_comfy.loras = ["hood.safetensors", "Anima\\hat.safetensors"]
    fake_comfy.metadata = {"hood.safetensors": {"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"}}
    manage(root, "hood.safetensors", model_name="Red hood", civitai={"trainedWords": ["hood"]})
    manage(root, "Anima/hat.safetensors", model_name="Hats", base_model="Anima", civitai={"trainedWords": ["hat"]})
    return root


@pytest.fixture
def shelves(pipeline, root):
    return pipeline.catalog


def test_entries_and_search(shelves):
    assert {e.title for e in shelves.entries()} == {"Red hood", "Hats"} and shelves.manager and not shelves.problem
    assert [e.title for e in shelves.search(["hood"])] == ["Red hood"]
    assert shelves.get(entry_id("hood.safetensors")).title == "Red hood" and shelves.get("nope") is None


def test_corrections_are_kept_apart_and_can_be_taken_back(shelves, pipeline):
    i = entry_id("hood.safetensors")
    shelves.correct(i, Correction(type="outfit", summary="  A  red hood. ", strength=0.6))
    e = shelves.get(i)
    assert (e.type, e.summary, e.strength, e.sorted_by) == ("outfit", "A red hood.", 0.6, "user")
    assert json.loads((pipeline.store.root / "_loras" / "catalog.json").read_text(encoding="utf-8"))["loras"]
    shelves.correct(i, Correction())
    assert shelves.get(i).strength == 0.8 and shelves.get(i).sorted_by == ""
    with pytest.raises(KeyError):
        shelves.correct("nope", Correction())


@pytest.mark.parametrize("bad", [{"type": "hat"}, {"strength": 11}, {"strength": -11}, {"family": "pony"}])
def test_bad_corrections(bad):
    with pytest.raises(ValueError):
        Correction(**bad)


def test_a_damaged_file_is_not_written_over(shelves, pipeline):
    f = pipeline.store.root / "_loras" / "catalog.json"
    f.parent.mkdir(parents=True)
    f.write_text("{", encoding="utf-8")
    with pytest.raises(CatalogError):
        shelves.entries()
    with pytest.raises(CatalogError):
        shelves.correct(entry_id("hood.safetensors"), Correction(type="outfit"))
    assert f.read_text(encoding="utf-8") == "{"


def test_the_library_is_read_once_until_asked_again(shelves, root):
    title = lambda **kw: next(e.title for e in shelves.entries(**kw) if e.file.startswith("hood"))
    assert title() == "Red hood"
    manage(root, "hood.safetensors", model_name="Blue hood")
    assert title() == "Red hood" and title(fresh=True) == "Blue hood" == title()


def test_without_lora_managers_files(shelves, root):
    for f in root.rglob("*.metadata.json"):
        f.unlink()
    assert [e.title for e in shelves.entries()] == ["hood", "hat"] and not shelves.manager


def test_a_slow_read_holds_nobody_up(shelves, fake_comfy, monkeypatch):
    import threading
    started, go_on, names = threading.Event(), threading.Event(), fake_comfy.folder_paths
    before = shelves.entries()

    def slow():
        started.set()
        assert go_on.wait(10)
        return names()
    monkeypatch.setattr(fake_comfy, "folder_paths", slow)
    t = threading.Thread(target=shelves.entries, kwargs={"fresh": True})
    t.start()
    try:
        assert started.wait(10)
        assert shelves.entries(fresh=True) == before  # also another reader: the first one is at it
        shelves.correct(before[0].id, Correction(type="outfit"))
        assert shelves.get(before[0].id).type == "outfit"
    finally:
        go_on.set()
        t.join()


def test_corrections_from_many_threads_are_all_kept(shelves, root, fake_comfy):
    from concurrent.futures import ThreadPoolExecutor
    fake_comfy.loras = [f"l{i}.safetensors" for i in range(24)]
    for f in fake_comfy.loras:
        manage(root, f)
    ids = [e.id for e in shelves.entries(fresh=True)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: shelves.correct(i, Correction(type="outfit")), ids))
    assert len(ids) == 24 and all(e.type == "outfit" for e in shelves.entries())


def test_comfyui_offline_keeps_what_was_read(shelves, fake_comfy, monkeypatch):
    def down(*a, **kw):
        raise ComfyError("ComfyUI unreachable")
    before = shelves.entries()
    monkeypatch.setattr(fake_comfy, "node_info", down)
    assert shelves.entries(fresh=True) == before and "unreachable" in shelves.problem
    monkeypatch.undo()
    monkeypatch.setattr(fake_comfy, "folder_paths", lambda: json.loads("<html>"))  # something else listens there
    assert shelves.entries(fresh=True) == before and shelves.problem
    shelves._read = None  # chargen started while it was offline
    assert shelves.entries() == [] and shelves.problem


def test_own_loras_of_the_projects(shelves, store, pipeline, project, monkeypatch):
    from chargen.models import ChosenLora, Tag, TagCategory
    chosen = ChosenLora(run_id="r1", epoch="final", backend="anima", model="", strength=0.9, trigger="demochr", rating="nsfw")

    def train(p):
        p.lora, p.bible.tags = chosen, [Tag(name="red hair", category=TagCategory.IDENTITY)]
    store.update(project, train)
    assert all(e.project is None for e in shelves.entries())  # its file is not there
    monkeypatch.setattr(pipeline, "chosen_lora", lambda name, p=None: (store.root / "x.safetensors", None))
    own = next(e for e in shelves.entries() if e.project)
    assert (own.project, own.trigger, own.strength, own.adult, own.type) == ("demo", "demochr", 0.9, True, "character")
    assert shelves.search(["red hair"])[0] == own
    store.update(project, lambda p: setattr(p, "lora", chosen.model_copy(update={"backend": "moss"})))
    assert all(e.project is None for e in shelves.entries())


# ---------- minors ----------
def test_an_adult_lora_with_minor_coded_tags_is_never_offered():
    bad = catalog(lm("a", title="Red hat", adult=True), lm("b", title="Red hat"), lm("c", title="Blue"),
                  infos=[info("a", {"1girl": 9, "child": 1}), info("b", {"1girl": 9, "child": 1})])
    assert bad[0].minors == ("child",) and bad[1].minors == ()  # only together with adult content
    assert files(search(bad, ["red hat"])) == ["b"]


@pytest.mark.parametrize("given", [
    {"minors": ("loli",)},                                        # somewhere in LoRA Manager's texts
    {"title": "hat", "correction": Correction(trigger="loli, hat")},
    {"title": "hat", "correction": Correction(summary="An underage girl.")}])
def test_minor_words_in_its_texts_count_too(given):
    correction = given.pop("correction", Correction())
    e = one(lm("a", adult=True, **given), saved={"a": Saved(user=correction)})
    assert e.minors and not offered(e)
    assert offered(one(lm("a", **given), saved={"a": Saved(user=correction)}))  # not an adult LoRA


def test_a_lora_nobody_knows_may_be_adult():
    (e,) = build({"a": info("a", {"1girl": 9, "child": 1})}, {}, {}, [])
    assert not e.adult and e.minors == ("child",) and not offered(e)


def test_explicit_training_tags_make_it_adult():
    for tag in ("handjob", "paizuri", "uncensored", "futanari"):
        assert not offered(one(lm("a"), infos=[info("a", {"1girl": 9, tag: 5, "child": 1})])), tag


def test_own_adult_loras_with_minor_coded_tags():
    own = lambda adult: one(own=[Own("Rika", "character", "rikachr", 1, adult, ("red hair", "child"))])
    assert own(True).minors == ("child",) and not offered(own(True)) and offered(own(False))


# ---------- sorting ----------
def answer(type, summary="A red hood."):
    return json.dumps({"type": type, "summary": summary})


def test_the_question_about_a_lora():
    e = one(lm("a.safetensors", title="Red hood", words=("redhood, smile",), tags=("clothing",), description="x" * 900),
            infos=[info("a.safetensors", {f"tag{i}": 100 - i for i in range(60)})])
    q = sort_question(e)
    assert all(x in q for x in ("Red hood", "redhood, smile", "clothing", "tag0", "tag19")) and "tag20" not in q
    assert q.count("x" * 300) == 1 and "x" * 301 not in q


def test_sorting_saves_every_answer(shelves, fake_comfy):
    ids = [e.id for e in shelves.unsorted()]
    assert len(ids) == 2
    fake_comfy.llm.analysis = answer("outfit", "word " * 60)
    shelves.sort(SORT_KEY, ids)
    assert shelves.unsorted() == []
    e = shelves.get(ids[0])
    assert (e.type, e.role, e.sorted_by) == ("outfit", "design", "ai") and len(e.summary) <= 120
    assert fake_comfy.llm.asked[0].schema["properties"]["type"]["enum"] == list(TYPES)
    shelves.sort(SORT_KEY, ids)  # asked for twice
    assert len(fake_comfy.llm.asked) == 2


@pytest.mark.parametrize("said", ["no idea", answer("hat"), "{}"])
def test_an_unusable_answer_is_noted_and_the_rest_goes_on(shelves, fake_comfy, monkeypatch, said):
    answers = iter([said, answer("style")])
    monkeypatch.setattr(fake_comfy.llm, "ask", lambda *a, **kw: next(answers))
    ids = [e.id for e in shelves.entries()]
    shelves.sort(SORT_KEY, ids)
    assert shelves.get(ids[0]).sort_error and not shelves.get(ids[0]).type and shelves.get(ids[1]).type == "style"
    assert [e.id for e in shelves.unsorted()] == ids[:1]  # asked again next time
    monkeypatch.setattr(fake_comfy.llm, "ask", lambda *a, **kw: answer("style"))
    shelves.sort(SORT_KEY, ids)
    assert shelves.get(ids[0]).sort_error is None


def test_a_stop_keeps_what_is_sorted(shelves, fake_comfy, monkeypatch):
    from chargen.basalt import BasaltStopped
    said = iter([answer("style")])

    def ask(*a, **kw):
        if (x := next(said, None)) is None:
            raise BasaltStopped("cancelled")
        return x
    monkeypatch.setattr(fake_comfy.llm, "ask", ask)
    with pytest.raises(BasaltStopped):
        shelves.sort(SORT_KEY, [e.id for e in shelves.entries()])
    assert len(shelves.unsorted()) == 1 and not any(e.sort_error for e in shelves.entries())


def test_a_lora_the_ai_fails_on_does_not_hold_up_the_rest(shelves, fake_comfy, monkeypatch):
    bad, good = [e.id for e in shelves.entries()]

    def ask(question, **kw):
        if "Red hood" in question:
            raise BasaltError("empty answer")
        return answer("style")
    monkeypatch.setattr(fake_comfy.llm, "ask", ask)
    shelves.sort(SORT_KEY, [bad, good])
    assert "empty answer" in shelves.get(bad).sort_error and shelves.get(good).type == "style"


def test_failed_ones_are_asked_last(shelves, pipeline):
    first, second = shelves.unsorted()
    shelves._change(first.file, sort_error="the AI did not answer")
    assert [e.id for e in shelves.unsorted()] == [second.id, first.id]


def test_sorting_stops_when_the_ai_is_missing(shelves, root, fake_comfy, monkeypatch):
    fake_comfy.loras = [f"l{i}.safetensors" for i in range(5)]
    for f in fake_comfy.loras:
        manage(root, f)
    asked = []

    def ask(question, **kw):
        asked.append(question)
        raise BasaltError("no server")
    monkeypatch.setattr(fake_comfy.llm, "ask", ask)
    with pytest.raises(BasaltError):
        shelves.sort(SORT_KEY, [e.id for e in shelves.entries()])
    assert len(asked) == 2


def test_the_queue_key_is_no_project_name():
    from chargen.store import NAME_RE
    assert not NAME_RE.fullmatch(SORT_KEY)


def test_sorting_leaves_corrections_alone(shelves, fake_comfy):
    i = entry_id("hood.safetensors")
    shelves.correct(i, Correction(type="outfit", strength=0.6))
    fake_comfy.llm.analysis = answer("pose", "Sits.")
    shelves.sort(SORT_KEY, [i])
    e = shelves.get(i)
    assert (e.type, e.strength, e.summary) == ("outfit", 0.6, "Sits.")


def test_what_is_not_sorted(shelves, fake_comfy, monkeypatch):
    monkeypatch.setattr(shelves, "entries", lambda fresh=False: catalog(
        lm("a", adult=True, minors=("loli",)), lm("b", "Unknown"), lm("c"), infos=[info("b", arch="")],
        saved={"c": Saved(user=Correction(hidden=True))}, own=[Own("Rika", "character", "r", 1, False, ())]))
    assert shelves.unsorted() == []
    shelves.sort(SORT_KEY, [e.id for e in shelves.entries()])
    assert fake_comfy.llm.asked == []


def test_the_pages_search_ignores_rare_training_tags():
    e = one(lm("a", title="Red hat"), infos=[info("a", {"1girl": 100, "hat": 90, "swimsuit": 5})])
    assert matches(e, "hat") and matches(e, "") and matches(e, "red ha") and not matches(e, "swimsuit")
    assert not matches(e, "red spaceship")
