import httpx
import pytest

from chargen.comfy import ComfyClient, ComfyError, JobFailed, OutputFile, parse_outputs

WF = {
    "9": {"class_type": "SaveImage", "inputs": {}, "_meta": {"title": "OUT_IMAGE"}},
    "3": {"class_type": "PreviewAny", "inputs": {}, "_meta": {"title": "OUT_TAGS"}},
}


def client(handler):
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://comfy")
    return ComfyClient(http=http, poll_interval=0, timeout=5)


def test_run_success_maps_outputs_by_title():
    calls = {"history": 0}

    def handler(req: httpx.Request):
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1"})
        if req.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [[0, "p1", {}, {}, []]], "queue_pending": []})
        if req.url.path == "/history/p1":
            calls["history"] += 1
            if calls["history"] == 1:
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"p1": {
                "status": {"status_str": "success", "completed": True, "messages": []},
                "outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]},
                            "3": {"text": ["1girl, solo"]}},
            }})
        raise AssertionError(req.url)

    seen = []
    res = client(handler).run(WF, on_queued=seen.append)
    assert seen == ["p1"]
    assert res.images["OUT_IMAGE"] == [OutputFile("a.png", "", "output")]
    assert res.text("OUT_TAGS") == "1girl, solo"


def test_execution_error_raises_job_failed():
    def handler(req):
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1"})
        return httpx.Response(200, json={"p1": {"status": {"status_str": "error", "completed": False, "messages": [
            ["execution_error", {"node_type": "KSampler", "exception_message": "CUDA out of memory"}]]}, "outputs": {}}})

    with pytest.raises(JobFailed, match="KSampler: CUDA out of memory"):
        client(handler).run(WF)


def test_rejected_prompt_raises_with_details():
    body = {
        "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation",
                  "details": "", "extra_info": {}},
        "node_errors": {"14": {"class_type": "UNETLoader", "dependent_outputs": ["9"], "errors": [
            {"type": "value_not_in_list", "message": "Value not in list",
             "details": "unet_name: 'x.safetensors' not in " + str([f"model_{i}.safetensors" for i in range(500)])}]}},
    }
    with pytest.raises(ComfyError) as err:
        client(lambda req: httpx.Response(400, json=body)).run(WF)
    msg = str(err.value)
    assert "Prompt outputs failed validation" in msg and "UNETLoader" in msg and "Value not in list" in msg
    assert len(msg) < 1000  # the huge allowed-values list is shortened


def test_upload_returns_name_with_subfolder(tmp_path):
    f = tmp_path / "x.png"
    f.write_bytes(b"png")
    handler = lambda req: httpx.Response(200, json={"name": "x.png", "subfolder": "chargen", "type": "input"})
    assert client(handler).upload_image(f, "x.png") == "chargen/x.png"


def test_ping_false_when_unreachable():
    def handler(req):
        raise httpx.ConnectError("refused")
    assert client(handler).ping() is False


def test_parse_outputs_ignores_untitled_non_text():
    res = parse_outputs({}, {"outputs": {"7": {"animated": [False]}}})
    assert res.images == {} and res.texts == {}


def test_partially_invalid_workflow_is_rejected_and_dequeued():
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path, req.content))
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1", "number": 0, "node_errors": {"5": {
                "class_type": "CLIPLoader", "errors": [{"message": "Value not in list", "details": "clip_name"}]}}})
        return httpx.Response(200, json={})

    with pytest.raises(ComfyError, match="CLIPLoader.*Value not in list"):
        client(handler).queue(WF)
    assert ("POST", "/queue", b'{"delete":["p1"]}') in seen  # the valid part must not run on its own


def _queue_handler(queue_body, history_entries):
    """history_entries: successive /history/p1 bodies; the last one repeats."""
    state = {"i": 0}

    def handler(req):
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1", "number": 0, "node_errors": {}})
        if req.url.path == "/queue":
            return httpx.Response(200, json=queue_body)
        if req.url.path == "/history/p1":
            body = history_entries[min(state["i"], len(history_entries) - 1)]
            state["i"] += 1
            return httpx.Response(200, json=body)
        raise AssertionError(req.url)
    return handler


DONE = {"p1": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {}}}


def test_job_removed_from_queue_fails_fast():
    handler = _queue_handler({"queue_running": [], "queue_pending": []}, [{}])
    with pytest.raises(JobFailed, match="removed from the ComfyUI queue"):
        client(handler).run(WF)


def test_pending_job_keeps_waiting():
    handler = _queue_handler({"queue_running": [], "queue_pending": [[3, "p1", {}, {}, []]]}, [{}, {}, DONE])
    assert client(handler).run(WF).images == {}


def test_job_finishing_between_history_and_queue_check_is_not_lost():
    handler = _queue_handler({"queue_running": [], "queue_pending": []}, [{}, DONE])
    assert client(handler).run(WF).images == {}


def test_wait_times_out():
    handler = _queue_handler({"queue_running": [[0, "p1", {}, {}, []]], "queue_pending": []}, [{}])
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://comfy")
    with pytest.raises(ComfyError, match="timed out"):
        ComfyClient(http=http, poll_interval=0, timeout=0).run(WF)


def test_interrupted_job_says_so():
    entry = {"p1": {"status": {"status_str": "error", "completed": False, "messages": [
        ["execution_start", {}], ["execution_interrupted", {"node_type": "KSampler"}]]}, "outputs": {}}}
    with pytest.raises(JobFailed, match="interrupted"):
        client(_queue_handler({}, [entry])).run(WF)


def test_history_http_error_raises_comfy_error():
    def handler(req):
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1", "node_errors": {}})
        return httpx.Response(500, text="boom")
    with pytest.raises(ComfyError, match="500"):
        client(handler).run(WF)


def test_folder_paths():
    handler = lambda req: httpx.Response(200, json={"vae": ["C:/m/vae"], "custom_nodes": ["C:/c"]})
    assert client(handler).folder_paths() == {"vae": ["C:/m/vae"], "custom_nodes": ["C:/c"]}


def test_free_memory_unloads_models():
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path, req.content))
        return httpx.Response(200)
    client(handler).free_memory()
    assert seen == [("POST", "/free", b'{"unload_models":true,"free_memory":true}')]


class Card:
    """A ComfyUI whose jobs load models; /free takes a few looks at the card to work."""

    def __init__(self):
        self.done, self.running, self.used, self.target, self.frees, self.tags = {}, 0, 2, 2, 0, 0

    def job(self, pid, gpu=True):
        self.done[pid] = {"status": {"completed": True}, "outputs": {}}
        if gpu:
            self.used = self.target = 11

    def __call__(self, req):
        path, gb = req.url.path, 2**30
        if path == "/system_stats":
            self.used = max(self.target, self.used - 3)
            return httpx.Response(200, json={"devices": [{"vram_total": 32 * gb, "vram_free": (32 - self.used) * gb}]})
        if path == "/queue":
            self.running -= (busy := self.running > 0)
            if busy and not self.running:
                self.job("users")
            return httpx.Response(200, json={"queue_running": [1] if busy else [], "queue_pending": []})
        if path == "/free":
            self.frees, self.target = self.frees + 1, 2
        if path == "/prompt":
            self.tags += 1
            self.job(f"tag{self.tags}", gpu=False)
            return httpx.Response(200, json={"prompt_id": f"tag{self.tags}"})
        if path == "/history":
            n = int(req.url.params["max_items"])
            return httpx.Response(200, json=dict(list(self.done.items())[-n:]))
        if path.startswith("/history/"):
            return httpx.Response(200, json=self.done)
        return httpx.Response(200)


@pytest.fixture
def card():
    c = Card()
    c.client = ComfyClient(http=httpx.Client(transport=httpx.MockTransport(c), base_url="http://comfy"),
                           poll_interval=0, timeout=5, settle=0.05)
    return c


def test_release_waits_until_the_models_have_left_the_card(card):
    assert card.client.holds_models()  # nothing known yet
    card.job("a")
    card.client.release()
    assert card.used == 2 and card.frees == 1 and not card.client.holds_models()
    card.job("b")
    assert card.client.holds_models()


def test_the_tagger_leaves_comfyui_released(card):
    card.client.release()
    card.client.run_on_cpu(WF)
    assert not card.client.holds_models()
    card.job("users")
    card.client.run_on_cpu(WF)  # after a job of the user's
    assert card.client.holds_models()


def test_a_job_that_still_runs_holds_the_card(card):
    """Also a render of our own that was stopped: ComfyUI ends it later, and only then is it in the history."""
    card.client.release()
    card.running = 2
    assert card.client.holds_models() and "users" not in card.done


def test_release_waits_for_the_users_job_and_frees_after_it(card):
    card.running = 3
    card.client.release()
    assert "users" in card.done and card.used == 2 and not card.client.holds_models()


def test_release_can_be_stopped(card):
    card.running = 10**9
    card.client.stop()
    with pytest.raises(JobFailed, match="cancelled"):
        card.client.release()


def test_release_without_a_card():
    def handler(req):
        return httpx.Response(200, json={"devices": []} if req.url.path == "/system_stats" else {})
    client(handler).release()


def test_stopped_client_refuses_to_queue():
    def handler(req):
        raise AssertionError("nothing may be sent")
    c = client(handler)
    c.stop()
    assert c.stopped()
    with pytest.raises(JobFailed, match="cancelled"):
        c.run(WF)
    c.resume()
    assert not c.stopped()


def test_stop_while_waiting_cancels_the_prompt_in_comfy():
    calls = []
    c = None

    def handler(req):
        calls.append((req.method, req.url.path))
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1"})
        if req.url.path == "/history/p1":
            c.stop()  # the user presses Stop while the job runs
            return httpx.Response(200, json={})
        if req.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [[0, "p1", {}, {}, []]], "queue_pending": []})
        if req.url.path == "/api/jobs/p1/cancel":
            return httpx.Response(200, json={"cancelled": True})
        raise AssertionError(req.url)
    c = client(handler)
    with pytest.raises(JobFailed, match="cancelled"):
        c.run(WF)
    assert ("POST", "/api/jobs/p1/cancel") in calls


def test_cancel_falls_back_on_older_comfy():
    calls = []

    def handler(req):
        calls.append((req.url.path, req.content))
        if req.url.path == "/api/jobs/p1/cancel":
            return httpx.Response(404)
        if req.method == "GET":
            return httpx.Response(200, json={"queue_running": [[0, running, {}, {}, []]], "queue_pending": []})
        return httpx.Response(200, json={})
    running = "p1"
    client(handler).cancel_prompt("p1")
    paths = [p for p, _ in calls]
    assert paths == ["/api/jobs/p1/cancel", "/queue", "/queue", "/interrupt"]
    assert b'"p1"' in calls[1][1] and b'"prompt_id"' in calls[3][1]
    calls.clear()
    running = "someone-else"  # never interrupt a prompt that is not ours
    client(handler).cancel_prompt("p1")
    assert [p for p, _ in calls] == ["/api/jobs/p1/cancel", "/queue", "/queue"]


def test_free_for_training_waits_until_the_card_is_free_but_not_for_the_users_jobs(card):
    """A training measures the VRAM that is left right after: /free only sets a flag. The user's own job is not
    waited for (a training waiting on it could not be cancelled)."""
    card.job("a")
    card.running = 10**9
    card.client.free_for_training()
    assert card.frees == 1 and card.used == 2


def test_free_for_training_without_a_card():
    def handler(req):
        return httpx.Response(200, json={"devices": []} if req.url.path == "/system_stats" else {})
    client(handler).free_for_training()
