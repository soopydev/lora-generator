"""The "Does this plan suit the LoRA?" card on the shots page, or the Dataset page where top-ups plan the shots."""
import html
import re

import pytest

from chargen.models import Candidate, PlanFit, Stage
from tests.conftest import questions as asked
from tests.test_pipeline_translate import library  # noqa: F401  (a fixture)
from tests.test_plan_check import boots, hates  # noqa: F401  (a fixture)
from tests.test_web import client  # noqa: F401  (a fixture)
from tests.test_web_translate import to_dataset


@pytest.fixture
def uni(store, boots):  # noqa: F811
    store.update("uni", lambda p: setattr(p, "stage", Stage.SHOTLIST))
    return "uni"


def page(client, url="/p/uni/shots"):  # noqa: F811
    r = client.get(url)
    assert r.status_code == 200
    return html.unescape(r.text)


def switch(text, axis, value):
    """The switch of one value: what is selected."""
    return re.search(rf'name="fit:{axis}:{re.escape(value)}" value="(\w+)" checked', text).group(1)


def test_check_then_apply(client, store, uni, fake_comfy):  # noqa: F811
    text = page(client)
    assert 'value="thigh-high boots"' in text and "a person who is wearing" in text
    fake_comfy.llm.answer = hates("chest up", "a cafe")
    r = client.post("/p/uni/fit/check", data={"teaches": "thigh-high boots"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/uni/shots#plan-fit"
    text = page(client)
    assert switch(text, "framing", "portrait") == "never" and switch(text, "background", "cafe") == "rarely"
    assert switch(text, "pose", "running") == "normal" and "would not be visible" in text
    assert any(s.framing == "portrait" for s in store.load("uni").shots)  # nothing changed yet
    r = client.post("/p/uni/fit/apply", data={"fit:framing:portrait": "never", "fit:background:cafe": "normal"},
                    follow_redirects=False)
    assert r.status_code == 303 and "replanned=" in r.headers["location"]
    p = store.load("uni")
    assert p.plan_fit.values == {"framing": {"portrait": "never"}} and all(s.framing != "portrait" for s in p.shots)
    text = page(client, r.headers["location"])
    assert "planned again" in text and switch(text, "background", "cafe") == "normal"


def test_a_refusal_keeps_the_switches(client, store, uni):  # noqa: F811
    data = {f"fit:framing:{f}": "never" for f in ("full_body", "cowboy_shot", "upper_body", "portrait")}
    r = client.post("/p/uni/fit/apply", data=data | {"fit:pose:running": "rarely"})
    text = html.unescape(r.text)
    assert r.status_code == 400 and "leave at least one framing on normal" in text
    assert switch(text, "pose", "running") == "rarely" and switch(text, "framing", "portrait") == "never"
    assert store.load("uni").plan_fit.values == {}
    assert client.post("/p/uni/fit/check", data={"teaches": " "}).status_code == 400
    assert client.post("/p/uni/fit/apply", data={"fit:pose:flying": "never"}).status_code == 400
    assert client.post("/p/uni/fit/apply", data={"fit:pose:running": "sometimes"}).status_code == 400
    assert client.post("/p/nope/fit/apply").status_code == 404


def test_while_the_ai_answers_the_card_refreshes_itself(client, store, pipeline, uni):  # noqa: F811
    pipeline.start_plan_check("uni", "boots")
    text = page(client)
    assert 'hx-select="#plan-fit"' in text and "0 of" in text and "fit:framing:portrait" not in text
    store.update("uni", lambda p: setattr(p.plan_fit, "queued", False))
    store.update("uni", lambda p: setattr(p.plan_fit, "error", "boom"))
    text = page(client)
    assert 'hx-select="#plan-fit"' not in text and "boom" in text and "/p/uni/fit/again" in text


def test_an_outdated_check_says_so(client, store, uni, fake_comfy):  # noqa: F811
    client.post("/p/uni/fit/check", data={"teaches": "boots"})
    assert "bible changed" not in page(client)
    store.update("uni", lambda p: setattr(p.bible, "description", "Red sandals."))
    assert "bible changed" in page(client)


def test_a_bible_not_finished_has_no_card(client, store, boots):  # noqa: F811
    store.update("uni", lambda p: setattr(p, "stage", Stage.BIBLE))
    assert 'id="plan-fit"' not in page(client)


def test_review_marks_images_that_do_not_suit(client, store, uni):  # noqa: F811
    def setup(p):
        p.stage = Stage.REVIEW
        for s in p.shots[:12]:
            s.framing = "portrait"
            s.candidates = [Candidate(id="c1", seed=1, status="failed")]
        p.plan_fit = PlanFit(values={"framing": {"portrait": "never"}})
    store.update("uni", setup)
    text = page(client, "/p/uni/review")
    assert text.count("does not suit this LoRA: portrait") == 12


def test_a_translated_lora_has_the_card_on_the_dataset_page(client, store, library, fake_comfy):  # noqa: F811
    to_dataset(client)
    text = page(client, "/p/money/dataset")
    assert 'id="plan-fit"' in text
    fake_comfy.llm.answer = hates("glaring")
    r = client.post("/p/money/fit/check", data={"teaches": "holding money"}, follow_redirects=False)
    assert r.headers["location"] == "/p/money/dataset#plan-fit" and asked(fake_comfy)
    assert switch(page(client, "/p/money/dataset"), "expression", "angry") == "never"
    r = client.post("/p/money/fit/apply", data={"fit:expression:angry": "never"}, follow_redirects=False)
    assert r.headers["location"].startswith("/p/money/dataset")
    client.post("/p/money/dataset/topup")
    shots = store.load("money").shots
    assert shots and all(s.expression != "angry" for s in shots)
    r = client.post("/p/money/fit/apply", data={"fit:expression:x": "never"})
    assert r.status_code == 400 and 'id="plan-fit"' in r.text


def test_the_dataset_page_of_a_drawn_project_links_to_the_shots_page(client, store, uni):  # noqa: F811
    store.update("uni", lambda p: setattr(p, "plan_fit", PlanFit(values={"angle": {"back": "never"}})))
    text = page(client, "/p/uni/dataset")
    assert 'id="plan-fit"' not in text and "/p/uni/shots#plan-fit" in text


# ---------- findings of the review (2026-12-14) ----------
def test_an_imports_shots_page_has_no_card(client, store, uni):  # noqa: F811
    store.update("uni", lambda p: setattr(p, "source", "import"))
    assert 'id="plan-fit"' not in page(client) and 'id="plan-fit"' in page(client, "/p/uni/dataset")


def test_a_check_goes_before_the_waiting_renders(store, pipeline, fake_comfy, uni):
    from fastapi.testclient import TestClient
    from chargen.web.app import create_app
    from chargen.worker import Worker
    worker = Worker()  # not started: everything waits
    for i in range(3):
        worker.submit(f"uni: shot s00{i}", print, "uni", i)
    with_queue = TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))
    with_queue.post("/p/uni/fit/check", data={"teaches": "boots"})
    assert [j.label for j in worker.jobs()][:2] == ["uni: check the plan", "uni: shot s000"]
    text = page(with_queue)
    assert "waiting for its turn" in text and "/queue" in text
