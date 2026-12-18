import pytest

from chargen.captions import build_tag_caption, clean_nl, nl_instruction, planned_tags
from chargen.models import CharacterBible, RunOptions, Shot, Tag, TagCategory as C

BIBLE = CharacterBible(
    trigger="atarichr", subject="1girl",
    tags=[Tag(name="blue hair", category=C.IDENTITY), Tag(name="school uniform", category=C.OUTFIT),
          Tag(name="anime coloring", category=C.STYLE)],
)


def _shot(**kw):
    base = dict(id="s001", framing="portrait", angle="side", pose="running", expression="smile", background="cafe",
                tagger_tags=["1girl", "blue hair", "school uniform", "smile", "indoors", "table", "anime coloring"])
    return Shot(**(base | kw))


def test_planned_tags_skip_pose_for_face_framings():
    assert planned_tags(_shot()) == ["portrait", "from side", "smile", "indoors", "cafe"]
    assert "running" in planned_tags(_shot(framing="full_body"))


def test_fixed_locked_prunes_identity_outfit_style():
    assert build_tag_caption(_shot(), BIBLE, RunOptions()) == "1girl, solo, atarichr, smile, indoors, table"


def test_varied_outfit_default_shot_gets_outfit_token():
    cap = build_tag_caption(_shot(), BIBLE, RunOptions(outfit_mode="varied"))
    assert cap.startswith("1girl, solo, atarichr, atarichr outfit, smile")
    assert "school uniform" not in cap


def test_alt_outfit_and_style_are_explicit():
    shot = _shot(outfit="hoodie, jeans", style="sketch", tagger_tags=["hoodie", "blue hair", "sketch"])
    cap = build_tag_caption(shot, BIBLE, RunOptions(outfit_mode="varied", style_mode="varied"))
    assert cap == "1girl, solo, atarichr, hoodie, jeans, sketch"


def test_nl_instruction_rules():
    fixed = nl_instruction(_shot(), BIBLE, RunOptions())
    assert '"atarichr"' in fixed and "Do not describe the clothing" in fixed and "Do not describe the art style" in fixed
    alt = nl_instruction(_shot(outfit="pajamas", style="sketch"), BIBLE, RunOptions(outfit_mode="varied"))
    assert "Describe the clothing briefly" in alt and "sketch style" in alt


def test_clean_nl():
    assert clean_nl('Caption: "atarichr sits in a cafe."\n', "atarichr") == "atarichr sits in a cafe."
    assert clean_nl("A girl sits in a cafe.", "atarichr") == "atarichr, a girl sits in a cafe."


def test_bible_tags_the_classifier_misses_are_still_pruned():
    bible = BIBLE.model_copy(update={"tags": BIBLE.tags + [Tag(name="glowing", category=C.IDENTITY),
                                                           Tag(name="gold trim", category=C.OUTFIT)]})
    cap = build_tag_caption(_shot(tagger_tags=["glowing", "gold trim", "table"]), bible, RunOptions())
    assert "glowing" not in cap and "gold trim" not in cap and "table" in cap


def test_empty_trigger_does_not_leak_outfit_token():
    cap = build_tag_caption(_shot(), BIBLE.model_copy(update={"trigger": ""}), RunOptions(outfit_mode="varied"))
    assert not any(t.endswith("outfit") for t in cap.split(", "))


def test_blank_alt_outfit_counts_as_default_outfit():
    cap = build_tag_caption(_shot(outfit=" , "), BIBLE, RunOptions())
    assert "school uniform" not in cap


def test_trigger_is_normalized_everywhere():
    bible = BIBLE.model_copy(update={"trigger": " AtariChr "})
    assert build_tag_caption(_shot(), bible, RunOptions()).startswith("1girl, solo, atarichr, smile")
    assert '"atarichr"' in nl_instruction(_shot(), bible, RunOptions())
    assert clean_nl("atarichr waves.", " AtariChr ") == "atarichr waves."


@pytest.mark.parametrize("raw,expected", [
    ("Atarichr sits in a cafe.", "atarichr sits in a cafe."),
    ('"Atarichr" sits in a cafe.', "atarichr sits in a cafe."),
    ("She wears the \u201cAtarichr outfit\u201d today.", "She wears the atarichr outfit today."),
    ("Anna waves.", None),
])
def test_clean_nl_canonicalizes_trigger(raw, expected):
    out = clean_nl(raw, "atarichr" if expected else "ann")
    assert out == (expected or "ann, anna waves.")


def test_clean_nl_keeps_inner_quotes_balanced():
    assert clean_nl('"Atarichr" smiles at the "camera"', "atarichr") == 'atarichr smiles at the "camera"'



def test_caption_describes_the_image_not_the_plan():
    # spike 1: a shot planned "from behind, neutral" rendered facing front and smiling
    shot = _shot(framing="cowboy_shot", angle="back", expression="neutral", background="park",
                 tagger_tags=["looking at viewer", "smile", "open mouth", "outdoors", "tree"])
    cap = build_tag_caption(shot, BIBLE, RunOptions())
    assert "from behind" not in cap and "closed mouth" not in cap and "cowboy shot" not in cap
    assert cap == "1girl, solo, atarichr, looking at viewer, smile, open mouth, outdoors, tree"
