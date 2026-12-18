"""Character designs: changes, undo, versions and the file they are kept in."""
import pytest
from pydantic import ValidationError

from chargen.designs import (Change, ChangeError, Design, DesignImage, DesignLora, DesignStore, Trait, apply, design_bible,
                             differences, edits, lora_change,
                             record, remove_lora, remove_trait, restore, text_change, trait_change, undo)

HOOD = DesignLora(file="hood.safetensors", title="Red hood", family="illustrious", role="design", trigger="redhood")


@pytest.fixture
def d():
    d = Design(name="mira")
    record(d, "new")
    return d


def tags(d):
    return [t.tag for t in d.traits]


def add(d, *names, group="hair", by="chat"):
    changes = [trait_change(d, group, n, by) for n in names]
    assert apply(d, changes, "added") == []
    return changes


def test_add_replace_and_remove_a_trait(d):
    add(d, "Red_Hair", "long hair")
    assert tags(d) == ["red hair", "long hair"]
    apply(d, [trait_change(d, "hair", "blue hair", "user", old="red hair")], "replaced")
    assert tags(d) == ["blue hair", "long hair"] and d.trait("blue hair").by == "user"
    apply(d, [remove_trait(d, "blue hair")], "removed")
    assert tags(d) == ["long hair"]
    assert [v.what for v in d.versions] == ["new", "added", "replaced", "removed"]


def test_each_tag_once_over_all_groups(d):
    add(d, "ribbon", group="hair")
    assert apply(d, [trait_change(d, "outfit", "Ribbon", "user")], "x") == ["ribbon is already in the design"]
    assert d.version == 2  # nothing changed: no version
    c = trait_change(d, "outfit", "ribbon", "user", old="ribbon")  # the same tag in another group
    assert apply(d, [c], "moved") == [] and d.trait("ribbon").group == "outfit"


def test_loras(d):
    assert apply(d, [Change(kind="lora", after=HOOD.model_dump())], "x") == []
    assert apply(d, [Change(kind="lora", after=HOOD.model_dump())], "x") == ["LoRA Red hood is already in the design"]
    c = lora_change(d, HOOD.file, strength=0.5, on=False)
    apply(d, [c], "x")
    assert d.loras[0].strength == 0.5 and d.enabled() == [] and c.text() == "LoRA Red hood: strength 0.8 → 0.5, off"
    undo(d, [c], "undo")
    assert d.enabled("illustrious") == [HOOD] and d.enabled("anima") == []
    apply(d, [remove_lora(d, HOOD.file)], "x")
    assert d.loras == []
    with pytest.raises(ChangeError):
        lora_change(d, HOOD.file, strength=1)


def test_values_out_of_range_are_refused(d):
    apply(d, [Change(kind="lora", after=HOOD.model_dump())], "x")
    with pytest.raises(ValidationError):
        lora_change(d, HOOD.file, strength=11)
    with pytest.raises(ValidationError):
        trait_change(d, "hats", "hat", "user")
    with pytest.raises(ValidationError):
        trait_change(d, "hair", "  ", "user")
    bad = Change(kind="trait", after={"group": "hats", "tag": "hat"})
    assert len(apply(d, [bad], "x")) == 1 and d.traits == []


def test_undo_takes_back_one_message(d):
    add(d, "red hair", by="user")
    changes = [trait_change(d, "hair", "blue hair", "chat", old="red hair"), trait_change(d, "face", "smile", "chat"),
               text_change(d, "scene", "sitting"), text_change(d, "subject", "1boy")]
    assert apply(d, changes, "chat") == [] and (d.scene, d.subject) == ("sitting", "1boy")
    before = d.version
    assert undo(d, changes, "undo") == []
    assert tags(d) == ["red hair"] and d.trait("red hair").by == "user" and d.subject == "1girl" and "standing" in d.scene
    assert d.version == before + 1 and all(c.undone for c in changes)
    assert undo(d, changes, "again") == [] and d.version == before + 1  # twice does nothing


def test_undo_never_overwrites_something_newer(d):
    changes = add(d, "red hair", "smile")
    apply(d, [trait_change(d, "hair", "red hair", "user", old="red hair")], "locked by the user")
    assert undo(d, changes, "undo") == ["red hair was changed since"]
    assert tags(d) == ["red hair"] and [c.undone for c in changes] == [False, True]
    add(d, "hat", group="accessories", by="user")  # another trait: no matter
    later = add(d, "choker", group="accessories")
    apply(d, [remove_trait(d, "hat")], "x")
    assert undo(d, later, "undo") == [] and tags(d) == ["red hair"]


def test_undo_of_a_removal_that_was_added_again(d):
    add(d, "hat")
    c = remove_trait(d, "hat")
    apply(d, [c], "x")
    add(d, "hat", by="user")
    assert undo(d, [c], "undo") == ["hat is already in the design"] and d.trait("hat").by == "user"


def test_the_rest_goes_on_when_a_change_does_not_fit(d):
    add(d, "hat")
    old = remove_trait(d, "hat")
    apply(d, [remove_trait(d, "hat")], "x")
    good = trait_change(d, "face", "smile", "chat")
    assert apply(d, [old, good], "x") == ["hat was removed since"]
    assert tags(d) == ["smile"] and old.undone and not good.undone


def image(iid, status="done"):
    return DesignImage(id=iid, status=status, family="anima", checkpoint="a", prompt="p", seed=1, version=1)


def test_restore(d):
    add(d, "red hair")
    d.images = [image("i1"), image("i2")]
    d.look = "i1"
    record(d, "pinned")
    n = d.version
    add(d, "hat")
    d.look = "i2"
    record(d, "pinned")
    restore(d, n)
    assert tags(d) == ["red hair"] and d.look == "i1" and d.versions[-1].what == f"back to version {n}"
    d.traits[0].tag = "blue hair"  # what is restored is a copy
    assert d.versions[n - 1].traits[0].tag == "red hair"
    d.images = [image("i2")]
    restore(d, n)
    assert d.look is None and len(d.images) == 1  # its image was deleted meanwhile
    with pytest.raises(ChangeError):
        restore(d, 99)


def test_kept_on_the_disk(d, tmp_path):
    add(d, "red hair")
    st = DesignStore(tmp_path)
    st.save(d)
    assert DesignStore(tmp_path).load("mira") == d and st.names() == ["mira"]
    assert (tmp_path / "_designs" / "mira.json").exists()
    st.image_dir("mira").mkdir()
    st.delete("mira")
    assert st.names() == [] and not st.image_dir("mira").exists()
    (tmp_path / "_designs" / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        st.load("bad")
    with pytest.raises(ValueError, match="invalid design name"):
        st.load("../x")


# ---------- what an image shows differently ----------
WORDS = frozenset({"long hair", "short hair", "choker", "red hair", "boots"})


def shown(**kw):
    return DesignImage(**(dict(id="i", status="done", path="i.png", family="anima", checkpoint="x", prompt="x", seed=1, version=1) | kw))


def test_differences(d):
    add(d, "long hair", "red hair"), add(d, "gold bikini", "choker", group="outfit")
    i = shown(traits=["long hair", "red hair", "choker", "boots"], scene="standing, ribbon", tags=[
        "1girl", "red hair", "short hair", "bikini", "breasts", "large breasts", "smile", "standing", "ribbon", "witch hat", "dark skin",
        "freckles", "loli", "watercolor", "looking at viewer", "skirt"])
    missing, extra = differences(d, i, WORDS)
    assert missing == ["long hair", "choker"]  # boots are no trait (any more)
    assert extra == [("hair", "short hair"), ("body", "large breasts"), ("accessories", "witch hat"), ("body", "dark skin"),
                     ("face", "freckles"), ("style", "watercolor"), ("outfit", "skirt")]
    assert differences(d, i, None)[0] == [] and differences(d, shown(unread=True, tags=["hat"]), WORDS) == ([], [])
    assert differences(d, shown(status="failed", tags=["hat"]), WORDS) == ([], [])


def test_the_way_to_an_shown(d):
    d.images = [shown(id="a"), shown(id="b", parent="a", instruction="short hair"), shown(id="c", parent="b", instruction="a hat"),
                shown(id="x", parent="x", instruction="odd")]
    assert [edits(d, i) for i in d.images] == [[], ["short hair"], ["short hair", "a hat"], ["odd"]]
    d.images = d.images[2:]
    assert edits(d, d.images[0]) == ["...", "a hat"]


def test_the_bible_of_a_design(d):
    d.subject, d.loras = "1boy", [HOOD]
    add(d, "red hair", by="user"), add(d, "Scowl", "tan", group="face"), add(d, "coat", group="outfit"), add(d, "sword", group="accessories")
    add(d, "watercolor", group="style")
    b = design_bible(d, "mirachr")
    assert (b.trigger, b.subject, b.description, b.outfit, b.style) == ("mirachr", "1boy", "tan, red hair", "coat, sword", "watercolor")
    assert [(t.name, t.category.value) for t in b.tags] == [("scowl", "other"), ("tan", "identity"), ("red hair", "identity"), ("coat", "outfit"),
                                                           ("sword", "outfit"), ("watercolor", "style")]
    d.description = "A tired knight."
    assert design_bible(d, "x").description == "A tired knight."


def test_differences_leave_out_what_is_no_trait(d):
    add(d, "gold bikini", "blue hoodie", group="outfit")
    words = WORDS | {"blue hoodie"}
    i = shown(traits=["gold bikini", "blue hoodie"], tags=[
        "skirt lift", "no shoes", "unworn hat", "adjusting eyewear", "wet hair", "hair visible through hair", "upskirt", "web address",
        "chibi inset", "rolling eyes", "cum on breasts", "yellow bikini", "side-tie bikini bottom", "bikini tan", "red hoodie",
        "low-cut armhole", "scowl", "closed mouth", "hime cut"])
    missing, extra = differences(d, i, words)
    assert missing == ["blue hoodie"]  # so the hoodie it does see is worth saying; the bikinis are the gold one
    assert extra == [("outfit", "red hoodie"), ("outfit", "low-cut armhole"), ("hair", "hime cut")]
