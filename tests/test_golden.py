import json

from tests.golden_cases import GOLDEN, character_golden


def test_character_flow_is_unchanged():
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(character_golden()))
    for section in expected:  # one assert per section keeps a failure readable
        assert actual[section] == expected[section], f"character {section} changed"
