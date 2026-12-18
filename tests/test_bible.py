from chargen.bible import build_bible, default_trigger, parse_json_block
from chargen.models import TagCategory as C

FENCE = "`" * 3  # VLMs often wrap JSON in a markdown fence


def test_parse_json_block_tolerates_chatter():
    assert parse_json_block(f'Sure! {FENCE}json\n{{"a": 1}}\n{FENCE}') == {"a": 1}
    assert parse_json_block("no json here") == {}


def test_build_bible():
    b = build_bible("1girl, solo, silver_hair, red hoodie, sketch, smile",
                    '{"subject": "1girl", "appearance": "silver hair", "outfit": "hoodie", "style": "cel"}')
    assert b.subject == "1girl"
    assert b.tags_in(C.IDENTITY) == ["silver hair"]
    assert b.tags_in(C.OUTFIT) == ["red hoodie"]
    assert b.tags_in(C.STYLE) == ["sketch"]
    assert "1girl" not in [t.name for t in b.tags]
    assert (b.description, b.outfit, b.style) == ("silver hair", "hoodie", "cel")


def test_default_trigger():
    assert default_trigger("My_Char-01") == "mychar01chr"


def test_build_bible_coerces_odd_json_types():
    b = build_bible("1boy, smile", '{"subject": ["1girl"], "appearance": null, "outfit": ["hoodie", "boots"], "style": 3}')
    assert b.subject == "1boy"  # a non-string subject falls back to the tagger
    assert (b.description, b.outfit, b.style) == ("", "hoodie, boots", "3")
