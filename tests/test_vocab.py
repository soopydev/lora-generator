from chargen.vocab import AXES, AXIS_ORDER, FRAMING_SIZE, PANEL_AS_SHOT, PANEL_KEYS, PANEL_SIZE


def test_axes_have_unique_keys_and_positive_weights():
    assert AXIS_ORDER == ["framing", "angle", "pose", "expression", "background"]
    for axis, values in AXES.items():
        assert values, axis
        assert all(v.weight > 0 for v in values.values())
        assert all(k == v.key for k, v in values.items())


def test_every_framing_has_a_size_divisible_by_64():
    for key in AXES["framing"]:
        w, h = FRAMING_SIZE[key]
        assert w % 64 == 0 and h % 64 == 0


def test_panels_map_to_valid_axis_values():
    assert set(PANEL_KEYS) == set(PANEL_AS_SHOT) == set(PANEL_SIZE)
    for attrs in PANEL_AS_SHOT.values():
        for axis, value in attrs.items():
            assert value in AXES[axis]


def test_incompatible_rules_use_valid_axes_and_values():
    from chargen.vocab import INCOMPATIBLE

    for rule in INCOMPATIBLE:
        for axis, value in rule.items():
            assert axis in AXES, rule
            assert value in AXES[axis], rule


def test_every_pose_planned_in_a_close_up_reaches_its_prompt():
    from chargen.shotlist import is_incompatible
    from chargen.vocab import CLOSE_UP_POSES
    allowed = {p for p in AXES["pose"] if not is_incompatible({"framing": "close_up", "pose": p})}
    assert allowed - CLOSE_UP_POSES == {"standing"}  # standing is the one pose a close-up may leave unsaid


def test_alt_outfits_grow_at_the_end():
    from chargen.vocab import DEFAULT_ALT_OUTFITS
    # appended, so the test grid's untrained pick (DEFAULT_ALT_OUTFITS[i]) keeps its old choices
    assert DEFAULT_ALT_OUTFITS[:6] == ["hoodie, jeans", "pajamas", "school uniform", "one-piece swimsuit",
                                       "black dress", "winter coat, scarf"]
    # spike 2026-12-04: kimono 0/3 on a character (her own outfit won), so it is not offered
    assert DEFAULT_ALT_OUTFITS[6:] == ["leather jacket, jeans", "turtleneck, pants", "overalls"]


def test_contrapposto_only_where_it_shows():
    from chargen.vocab import POSE_LIMITS
    # spike 2026-12-04: the hip shift read from the front and three-quarter; from behind it was plain standing
    assert POSE_LIMITS["contrapposto"][0] == ("front", "three_quarter")
