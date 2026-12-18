"""Corrected readings (design 2026-12-13, plan 2026-12-14): rules and fixes over the tagger's own reading."""
import pytest

from chargen.corrections import apply_changes, change, change_core, set_reading
from chargen.kinds import kind_of
from chargen.models import Candidate, CharacterBible, Project, Shot, Tag, TagCategory, TagChange
from chargen.rating import item_minor_tags, minor_flags
from chargen.tags import split_tags

RENAME = TagChange(op="rename", tag="collar", to="choker")
IGNORE = TagChange(op="remove", tag="hat")


def project(tags="1girl, collar, hat, smile", caption=True, **kw) -> Project:
    p = Project(name="demo", input_image="x.png",
                bible=CharacterBible(trigger="abcchr", tags=[Tag(name="silver hair", category=TagCategory.IDENTITY)]), **kw)
    p.options.outfit_mode = "varied"
    s = Shot(id="s001", framing="full_body", angle="front", pose="standing", expression="smile", background="white",
             outfit="dress", candidates=[Candidate(id="c1", seed=1, status="done", path="a.png")], approved="c1")
    p.shots = [s]
    set_reading(p, s.candidates[0], split_tags(tags))
    if caption:
        set_reading(p, s, split_tags(tags))
        s.tags_caption, s.nl_caption = kind_of(p).tag_caption(p, s), "abcchr smiles."
    return p


def test_changes_in_order():
    assert apply_changes(["a", "collar", "b"], [RENAME]) == ["a", "choker", "b"]
    assert apply_changes(["choker", "collar"], [RENAME]) == ["choker"]
    assert apply_changes(["a"], [RENAME, IGNORE]) == ["a"]
    assert apply_changes(["a", "hat"], [IGNORE, TagChange(op="add", tag="Hat_Band"), TagChange(op="add", tag="a")]) == [
        "a", "hat band"]


@pytest.mark.parametrize("bad", [dict(op="rename", tag="a"), dict(op="add", tag=""), dict(op="add", tag="a, b"),
                                 dict(op="rename", tag="a", to="A")])
def test_a_change_names_one_tag(bad):
    with pytest.raises(ValueError):
        TagChange(**bad)


def test_rules_only_ignore_or_rename():
    with pytest.raises(ValueError):
        project(rules=[TagChange(op="add", tag="a")])


def test_a_rule_changes_every_reading_and_deleting_it_restores_them():
    p = project()
    s, c = p.shots[0], p.shots[0].candidates[0]
    assert c.read == [] and s.tagger_read == []  # nothing corrected: one reading
    change(p, lambda: p.rules.extend([RENAME, IGNORE]))
    assert c.tags == s.tagger_tags == ["1girl", "choker", "smile"]
    assert c.read == s.tagger_read == ["1girl", "collar", "hat", "smile"]
    set_reading(p, c, ["hat", "collar"])  # a new tagger pass
    assert c.tags == ["choker"]
    change(p, lambda: p.rules.clear())
    assert c.tags == ["hat", "collar"] and c.read == []
    assert s.tagger_tags == ["1girl", "collar", "hat", "smile"]


def test_a_fix_belongs_to_one_image_and_comes_after_the_rules():
    p = project(rules=[RENAME])
    s, c = p.shots[0], p.shots[0].candidates[0]
    other = Candidate(id="c2", seed=2)
    s.candidates.append(other)
    set_reading(p, other, ["collar"])
    change(p, lambda: c.fixes.extend([TagChange(op="remove", tag="choker"), TagChange(op="add", tag="thigh strap")]))
    assert c.tags == s.tagger_tags == ["1girl", "hat", "smile", "thigh strap"] and other.tags == ["choker"]


def test_captions_follow_and_keep_the_users_edits():
    p = project()
    s = p.shots[0]
    p.options.outfit_mode = "varied"
    untouched = s.tags_caption
    change(p, lambda: p.rules.append(TagChange(op="rename", tag="smile", to="grin")))
    assert split_tags(s.tags_caption) == ["grin" if t == "smile" else t for t in split_tags(untouched)]
    s.tags_caption = "my own words, " + s.tags_caption
    change(p, lambda: s.candidates[0].fixes.append(TagChange(op="add", tag="waving")))
    assert split_tags(s.tags_caption)[0] == "my own words" and "waving" in split_tags(s.tags_caption)
    before = s.tags_caption
    change(p, lambda: s.candidates[0].fixes.append(TagChange(op="add", tag="silver hair")))
    assert s.tags_caption == before  # the trigger stands for it
    s.tags_caption = ""
    change(p, lambda: p.rules.clear())
    assert s.tags_caption == ""  # no caption yet: none is made up


def test_core_tags_follow_a_change():
    p = project()
    change_core(p, TagChange(op="add", tag="thigh strap"))
    change_core(p, TagChange(op="rename", tag="silver hair", to="white hair"))
    assert [t.name for t in p.bible.tags] == ["white hair", "thigh strap"]
    assert p.bible.tags[0].category == TagCategory.IDENTITY  # a new name for the same trait
    change_core(p, TagChange(op="remove", tag="thigh strap"))
    change_core(p, TagChange(op="add", tag="white hair"))
    assert [t.name for t in p.bible.tags] == ["white hair"]


@pytest.mark.parametrize("hide", [TagChange(op="remove", tag="child"), TagChange(op="rename", tag="child", to="petite")])
@pytest.mark.parametrize("as_rule", [True, False])
def test_no_correction_hides_a_minor(hide, as_rule):
    p = project("1girl, child, smile", rating="nsfw")
    s, c = p.shots[0], p.shots[0].candidates[0]
    change(p, lambda: (p.rules if as_rule else c.fixes).append(hide))
    assert "child" not in c.tags and "child" not in s.tagger_tags and "child" not in s.tags_caption
    assert item_minor_tags(p, s) == ["child"]
    assert any("reads as a minor (child)" in x for x in minor_flags(p, c))


def test_a_minor_reading_of_the_caption_pass_alone_is_kept():
    p = project("1girl, smile", rating="nsfw")
    s = p.shots[0]
    set_reading(p, s, ["1girl", "child"])
    change(p, lambda: p.rules.append(TagChange(op="remove", tag="child")))
    assert s.tagger_tags == ["1girl"] and item_minor_tags(p, s) == ["child"]


def test_every_tagger_pass_is_corrected(pipeline, store, project_name, fake_comfy):
    def setup(p):
        p.rules = [TagChange(op="rename", tag="red hoodie", to="crimson hoodie")]
        p.bible.trigger = "abcchr"
        p.shots = [Shot(id="s001", framing="full_body", angle="front", pose="standing", expression="smile",
                        background="white")]
    store.update(project_name, setup)
    (cid,) = pipeline.queue_candidates(project_name, ("shot", "s001"), 1)
    pipeline._set(project_name, ("shot", "s001"), cid, status="done", path="shots/a.png",
                  tags=split_tags(fake_comfy.tags))
    c = store.load(project_name).shot("s001").candidates[0]
    assert "crimson hoodie" in c.tags and "red hoodie" in c.read
    store.path(project_name, "shots/a.png").write_bytes(b"x")
    pipeline.approve(project_name, ("shot", "s001"), cid)
    pipeline.caption_shot(project_name, "s001")
    s = store.load(project_name).shot("s001")
    assert "crimson hoodie" in s.tagger_tags and "red hoodie" in s.tagger_read


@pytest.fixture
def project_name(store):
    from tests.conftest import png_bytes
    store.create("rules", "source.png", png_bytes((800, 1200)))
    return "rules"


# ---------- findings of the review ----------
def test_a_fix_stays_whatever_rule_comes_later():
    p = project()
    s, c = p.shots[0], p.shots[0].candidates[0]
    change(p, lambda: c.fixes.append(RENAME))
    change(p, lambda: p.rules.append(TagChange(op="remove", tag="collar")))
    assert "choker" in c.tags and "collar" not in c.tags
    c.fixes = [TagChange(op="remove", tag="collar")]
    change(p, lambda: setattr(p, "rules", [RENAME]))
    assert "choker" not in c.tags and "collar" not in c.tags and s.tagger_tags == c.tags
    # what an earlier fix changed is not changed again by its old name
    c.fixes = [TagChange(op="rename", tag="hat", to="cap"), TagChange(op="add", tag="hat"), TagChange(op="remove", tag="hat")]
    change(p, lambda: None)
    assert "cap" in c.tags and "hat" not in c.tags


def test_a_tag_deleted_from_a_caption_does_not_come_back_renamed():
    p = project("1girl, collar, hat, grin, waving")
    s = p.shots[0]
    s.tags_caption = ", ".join(t for t in split_tags(s.tags_caption) if t != "grin")
    change(p, lambda: p.rules.append(TagChange(op="rename", tag="grin", to="smile")))
    assert "smile" in s.tagger_tags and "smile" not in split_tags(s.tags_caption)
    s.tags_caption = "my words, " + s.tags_caption
    at = split_tags(s.tags_caption).index("waving")
    change(p, lambda: p.rules.append(TagChange(op="rename", tag="waving", to="arm up")))
    assert split_tags(s.tags_caption).index("arm up") == at  # in its place


def test_a_core_tag_the_app_does_not_know_belongs_to_the_identity():
    p = project()
    change_core(p, TagChange(op="add", tag="floating object"))
    assert p.bible.tags[-1].category == TagCategory.IDENTITY  # "other" would not be absorbed by the trigger


def test_imported_axes_follow_the_corrected_reading():
    p = project()
    s = p.shots[0]
    s.imported, s.angle = True, "unknown"
    change(p, lambda: s.candidates[0].fixes.append(TagChange(op="add", tag="from behind")))
    assert s.angle == "back"


def test_a_rule_does_not_hide_a_minor_from_an_imported_bible():
    p = project("1girl, child, silver hair", rating="nsfw", source="import", rules=[TagChange(op="remove", tag="child")])
    p.shots[0].imported = True
    bible = kind_of(p).build_bible(p, [("1girl", "{}")])
    assert "child" in [t.name for t in bible.tags]


def test_what_verdicts_check_survives_a_new_probe_and_a_renamed_core_tag():
    from chargen.models import ProbeCell
    from tests.test_translated import concept, shot
    p = concept(tags=["money"])
    lora = p.source_lora
    lora.checkpoints, lora.strength, lora.readable = ["a"], 0.8, ["money"]
    lora.probe = [ProbeCell(id="b1", seed=1, status="done", checkpoint="a", strength=1.2, text="", tags=["money"])]
    s = shot(pose="action")
    s.candidates = [Candidate(id="c", seed=1, status="done", path="a.png", tags=["1girl", "hat"])]
    p.shots = [s]
    change(p, lambda: s.candidates[0].fixes.append(TagChange(op="remove", tag="hat")))
    assert lora.readable == ["money"]
    r = TagChange(op="rename", tag="money", to="cash")
    change(p, lambda: (p.rules.append(r), change_core(p, r)))
    assert lora.readable == ["cash"] and p.bible.tags == ["cash"]
