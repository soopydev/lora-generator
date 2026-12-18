import json

from tests.golden_concept_cases import GOLDEN, concept_golden


def test_outfit_and_one_person_action_flows_are_unchanged():
    """Interaction concepts must not change outfits or one-person actions. Regenerate only on purpose."""
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(concept_golden()))
    assert list(actual) == list(expected)
    for case in expected:  # one assert per section keeps a failure readable
        for section in expected[case]:
            assert actual[case][section] == expected[case][section], f"{case} {section} changed"


def test_pov_flows_are_unchanged():
    """POV actions (first-person). Regenerate only on purpose: `uv run python -m tests.golden_pov_cases --write`."""
    from tests.golden_pov_cases import GOLDEN as POV_GOLDEN, pov_golden
    expected = json.loads(POV_GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(pov_golden()))
    assert list(actual) == list(expected)
    for case in expected:
        for section in expected[case]:
            assert actual[case][section] == expected[case][section], f"{case} {section} changed"
