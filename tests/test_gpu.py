"""Who has the graphics card: ComfyUI's models and the AI's never hold it together (design 2026-12-17). FakeComfy and
FakeLlm also refuse in every other test to run while the other one holds it."""
import re
from pathlib import Path

import httpx
import pytest

import chargen.pipeline
from chargen.basalt import BasaltError
from chargen.comfy import ComfyClient, ComfyError, ComfyOffline
from chargen.llm_prompts import ANALYZE, ANALYZE_CONCEPT, CAPTION, CHARACTER_SCHEMA, concept_schema
from chargen.pipeline import AdultsOnlyError, PipelineError
from tests.conftest import png_bytes


@pytest.fixture
def panel(pipeline, project):
    """Renders the front panel of the demo project."""
    def draw() -> str:
        (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
        pipeline.render_panel(project, "front", cid)
        return cid
    return draw


def look(pipeline, store, name="demo"):
    return pipeline.ask_visible(store.load(name), "input/source.png", "a collar", ["collar"])


def test_the_card_changes_hands_only_when_it_has_to(pipeline, store, project, fake_comfy, panel):
    panel()
    look(pipeline, store)
    look(pipeline, store)
    pipeline._tags_or_empty(project, "input/source.png")  # on the CPU: the AI keeps the card
    look(pipeline, store)
    panel()
    assert fake_comfy.events == ["render", "tag", "free", "ask", "ask", "tag", "ask", "unload", "render", "tag"]


def test_the_users_own_comfyui_job_between_two_questions(pipeline, store, project, fake_comfy):
    look(pipeline, store)
    fake_comfy.vram = 12 * 2**30
    look(pipeline, store)
    assert fake_comfy.events == ["ask", "unload", "free", "ask"]


def test_without_the_card_nothing_renders_or_trains(pipeline, store, project, fake_comfy, panel):
    fake_comfy.llm.fail_unload = BasaltError("Basalt did not unload its model: busy")
    cid = panel()
    c = store.load(project).panel("front").candidate(cid)
    assert c.status == "failed" and "did not unload" in c.error and fake_comfy.runs == []
    with pytest.raises(PipelineError, match="did not unload"):
        pipeline.free_gpu()


def test_a_training_gets_the_card_also_when_comfyui_does_not_answer(pipeline, store, project, fake_comfy, monkeypatch):
    look(pipeline, store)

    def offline():
        raise ComfyError("offline")
    monkeypatch.setattr(fake_comfy, "free_memory", offline)
    pipeline.free_gpu()
    assert not fake_comfy.llm.loaded


def test_a_training_waits_until_comfyui_has_left_the_card(pipeline, store, project, fake_comfy):
    """/free only sets a flag: the training measures the free VRAM right after (training.moss_vram_plan)."""
    look(pipeline, store)
    pipeline.free_gpu()
    assert fake_comfy.events[-2:] == ["free", "settled"] and not fake_comfy.llm.loaded


def test_only_the_tagger_runs_without_taking_the_card():
    source = Path(chargen.pipeline.__file__).read_text(encoding="utf-8")
    assert len(re.findall(r"self\.comfy\.run\(", source)) == 1  # in _run_gpu
    assert len(re.findall(r"self\.comfy\.run_on_cpu\(", source)) == 1  # in _tags


def test_a_stop_reaches_the_ai_and_the_next_job_resumes_it(pipeline, fake_comfy):
    from types import SimpleNamespace
    pipeline.stop_job(SimpleNamespace(fn=pipeline.analyze, project="demo"))
    assert fake_comfy.stopped() and fake_comfy.llm.stopped
    pipeline.resume_jobs()
    assert not fake_comfy.stopped() and not fake_comfy.llm.stopped


def test_each_kind_of_question_has_its_prompt(pipeline, store, project, concept_project, fake_comfy):
    pipeline.analyze(project)
    pipeline.analyze(concept_project)
    first, *rest = fake_comfy.llm.asked
    assert (first.system, first.schema, first.think) == (ANALYZE, CHARACTER_SCHEMA, True)
    assert first.image == store.path(project, "input/source.png")
    assert [(a.system, a.schema) for a in rest] == [(ANALYZE_CONCEPT["outfit"], concept_schema("outfit"))] * 2


@pytest.mark.parametrize("kind", ["outfit", "action"])
def test_the_schema_has_the_keys_the_prompt_asks_for(kind):
    from chargen.concept_bible import analyze_prompt
    assert re.findall(r'"(\w+)" \(', analyze_prompt(kind)) and set(re.findall(r'"(\w+)" \(', analyze_prompt(kind))) == set(
        concept_schema(kind)["properties"])


def test_a_dead_ai_fails_the_analysis_with_its_message(pipeline, store, project, fake_comfy):
    fake_comfy.llm.fail = BasaltError("Basalt's model is missing")
    pipeline.analyze(project)
    assert store.load(project).analyze_error == "Basalt's model is missing"


def test_adult_projects_are_not_refused_by_our_own_prompts(pipeline, store, project, concept_project, fake_comfy):
    store.create_concept("act", "action", [("a.png", png_bytes())])
    for name in (project, concept_project, "act"):
        store.update(name, lambda p: setattr(p, "rating", "explicit"))
        pipeline.analyze(name)
        assert store.load(name).analyze_error is None


def test_a_caption_prompt_about_a_minor_is_refused(pipeline, store, concept_project, fake_comfy):
    p = store.load(concept_project)
    p.rating = "explicit"
    with pytest.raises(AdultsOnlyError):
        pipeline._describe(p, "input/ref1.png", "Describe the schoolgirl", CAPTION)
    assert fake_comfy.runs == [] and fake_comfy.llm.asked == []


def test_a_question_is_asked_while_comfyui_is_offline(pipeline, fake_comfy, monkeypatch):
    asked = []

    def fails(e):
        def holds():
            asked.append(e)
            raise e
        monkeypatch.setattr(fake_comfy, "holds_models", holds)
    fails(ComfyError("timed out"))
    with pytest.raises(ComfyError):  # it hangs, perhaps with its models on the card
        pipeline._llm_turn()
    fails(ComfyOffline("nothing on its port"))
    pipeline._llm_turn()
    pipeline._llm_turn()
    assert len(asked) == 2  # looking for it takes 2 s on Windows: not before every question
    pipeline._comfy_off_until = 0.0
    pipeline._llm_turn()
    assert len(asked) == 3


def test_a_refused_connection_is_not_a_timeout():
    def client(error):
        def handler(request):
            raise error("x", request=request)
        return ComfyClient(http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)))
    with pytest.raises(ComfyOffline):
        client(httpx.ConnectError).holds_models()
    for error in (httpx.ReadTimeout, httpx.ConnectTimeout):
        with pytest.raises(ComfyError) as e:
            client(error).holds_models()
        assert not isinstance(e.value, ComfyOffline)
