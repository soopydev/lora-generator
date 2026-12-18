import pytest

from chargen.refs import Ref, legend, numbering, ref_lines, render

A = Ref("concept", "the side view of the outfit on a mannequin", panel="side")
B = Ref("source1", "reference image 1", source=0)


def test_numbering_follows_the_order_passed():
    assert numbering([A, B]) == {"concept": "<image1>", "source1": "<image2>"}
    assert numbering([B, A]) == {"source1": "<image1>", "concept": "<image2>"}


def test_duplicate_roles_are_refused():
    with pytest.raises(ValueError):
        numbering([A, A])


def test_ref_lines():
    assert ref_lines([A, B]) == ["<image1> is the side view of the outfit on a mannequin.", "<image2> is reference image 1."]


def test_render_replaces_known_roles_only():
    text = "Dress {person1} like {concept}; keep {unknown} and {} as they are."
    assert render(text, [A]) == "Dress {person1} like <image1>; keep {unknown} and {} as they are."


def test_legend():
    assert legend([A, B]) == [("<image1>", "concept"), ("<image2>", "source1")]


def test_ref_lines_refuse_duplicate_roles_too():
    with pytest.raises(ValueError):
        ref_lines([A, A])


def test_every_module_imports_on_its_own():
    """Kind modules import export / coverage / lora_grid, which import chargen.kinds back: each module must still
    be importable first, in a fresh interpreter."""
    import subprocess
    import sys
    for mod in ("chargen.export", "chargen.coverage", "chargen.lora_grid", "chargen.kinds", "chargen.kinds.character", "chargen.kinds.concept",
                "chargen.pipeline", "chargen.web.app"):
        r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True)
        assert r.returncode == 0, f"{mod}: {r.stderr[-500:]}"
