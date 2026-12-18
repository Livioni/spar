"""Franka API contract tests with the real SPAR prompt/response path and a stub vLLM."""
from __future__ import annotations

import base64
import io
import json
import math
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("pydantic", minversion="2")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from deploy.franka_server import MODEL_NAME, create_app

# Rz(pi/2) Rx(pi/2); translation retains more precision than the policy prompt.
POSE = [0, 1, 0, 0,  0, 0, 1, 0,  1, 0, 0, 0,  0.44934, -0.01127, 0.26249, 1]
STATE = {"O_T_EE": POSE, "gripper_width_m": 0.077}
# The actual client supplies the opening JSON header via assistant prefill.
COMPLETION = ' -1, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}\n```'


@pytest.fixture
def api():
    with TestClient(create_app()) as client:
        yield client


def create(api, wrist=True):
    cameras = {"agentview": "Scene camera"}
    if wrist:
        cameras = {"wrist": "Gripper camera", **cameras}
    result = api.post("/v1/sessions", json={"instruction": "Pick up the bowl", "cameras": cameras})
    assert result.status_code == 201
    assert set(result.json()) == {"session_id"}
    return "/v1/sessions/" + result.json()["session_id"]


def observation(wrist=True):
    image = io.BytesIO()
    Image.new("RGB", (16, 16), "green").save(image, format="JPEG")
    jpeg = base64.b64encode(image.getvalue()).decode()
    return {"step_id": 0, "state": STATE, "images": {"wrist": jpeg, "agentview": jpeg} if wrist else {"agentview": jpeg}}


def json_stream(body):
    return io.BytesIO(json.dumps(body).encode())


def completion(text=COMPLETION):
    return json_stream({"choices": [{"message": {"content": text}}]})


def test_single_arm_history_camera_order_and_retries(api, monkeypatch):
    requests = []

    def generate(req, timeout):
        requests.append(json.loads(req.data))
        return completion()

    monkeypatch.setattr(urllib.request, "urlopen", generate)
    dual_view, scene_only = create(api), create(api, wrist=False)
    body = observation()
    first = api.post(dual_view + "/steps", json=body)
    assert first.status_code == 200
    assert first.json()["delta_action"]["arm"]["x"] == -1
    assert first.json()["target"]["gripper"] == "hold"
    assert first.json()["target"]["O_T_EE"] == pytest.approx([*POSE[:12], 0.43934, *POSE[13:]])
    prompt = requests[0]
    assert prompt["model"] == MODEL_NAME
    assert prompt["chat_template_kwargs"] == {"enable_thinking": False}
    assert prompt["continue_final_message"] and not prompt["add_generation_prompt"]
    assert prompt["messages"][-1]["content"].endswith('{"arm": {"x":')
    blocks = prompt["messages"][-2]["content"]
    assert json.loads(blocks[0]["text"].splitlines()[0]) == {
        "arm": {"x": 44.9, "y": -1.1, "z": 26.2, "roll": 1.57, "pitch": 0, "yaw": 1.57},
        "gripper": {"width": 7.7},
    }
    assert [block["text"] for block in blocks if block["type"] == "text"][1:] == ["[agentview]", "[wrist]"]

    assert api.post(dual_view + "/steps", json=body).json() == first.json()
    changed = {**STATE, "gripper_width_m": 0}
    assert api.post(dual_view + "/steps", json={**body, "state": changed}).status_code == 409
    assert api.post(dual_view + "/steps", json={**body, "step_id": 2}).status_code == 409
    assert len(requests) == 1
    assert api.post(dual_view + "/steps", json={**body, "step_id": 1}).status_code == 200
    assert len(requests[-1]["messages"]) == 5
    assert api.post(dual_view + "/steps", json=body).status_code == 409
    other = api.post(scene_only + "/steps", json=observation(False))
    assert other.status_code == 200
    assert other.json()["session_id"] == scene_only.split("/")[-1]
    assert len(requests[-1]["messages"]) == 3
    assert "Franka" in requests[-1]["messages"][0]["content"]
    assert api.delete(dual_view).status_code == 204
    assert api.post(dual_view + "/steps", json=body).status_code == 404


@pytest.mark.parametrize(("width", "command"), [(2, "open"), (-2, "close")])
def test_target_adds_base_translation_and_measured_rpy(api, monkeypatch, width, command):
    action = {"arm": {"x": -1, "y": 2.5, "z": -3, "roll": -math.pi / 2, "pitch": math.pi / 2, "yaw": 0},
              "gripper": {"width": width}}
    suffix = json.dumps(action).removeprefix('{"arm": {"x":') + '\n```'
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: completion(suffix))
    response = api.post(create(api) + "/steps", json=observation())
    assert response.status_code == 200
    target = response.json()["target"]
    assert target["gripper"] == command
    # The angles after addition are roll=0, pitch=pi/2, yaw=pi/2.
    expected = [0, 0, -1, 0,  -1, 0, 0, 0,  0, 1, 0, 0,  0.43934, 0.01373, 0.23249, 1]
    assert target["O_T_EE"] == pytest.approx(expected)


def test_backend_and_validation_errors_do_not_advance_step(api, monkeypatch):
    path = create(api, wrist=False) + "/steps"
    body = observation(False)
    for bad in [
        {"images": {}},
        {"images": {"wrist": body["images"]["agentview"]}},
        {"images": {"agentview": "not a jpeg"}},
        {"state": {**STATE, "O_T_EE": POSE[:-1]}},
        {"state": {**STATE, "O_T_EE": [*POSE[:3], 0.4, *POSE[4:]]}},
        {"state": {**STATE, "O_T_EE": [0, 2, *POSE[2:]]}},
        {"state": {**STATE, "O_T_EE": [0, -1, *POSE[2:]]}},
        {"state": {**STATE, "gripper_width_m": -0.01}},
        {"state": {**STATE, "gripper_width_m": True}},
    ]:
        assert api.post(path, json={**body, **bad}).status_code == 422
    nan_body = {**body, "state": {**STATE, "gripper_width_m": float("nan")}}
    assert api.post(path, content=json.dumps(nan_body), headers={"Content-Type": "application/json"}).status_code == 422

    prompts = []
    replies = iter(["unavailable", "invalid", COMPLETION])

    def generate(req, timeout):
        prompts.append(json.loads(req.data)["messages"])
        reply = next(replies)
        if reply == "unavailable":
            raise urllib.error.URLError("offline")
        return completion(reply)

    monkeypatch.setattr(urllib.request, "urlopen", generate)
    assert api.post(path, json=body).status_code == 503
    assert api.post(path, json=body).status_code == 502
    assert api.post(path, json=body).status_code == 200
    assert prompts[0] == prompts[1] == prompts[2]


def test_concurrent_duplicate_calls_model_once(api, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def generate(req, timeout):
        assert not entered.is_set()
        entered.set()
        assert release.wait(5)
        return completion()

    monkeypatch.setattr(urllib.request, "urlopen", generate)
    path = create(api) + "/steps"
    body = observation()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(api.post, path, json=body)
        assert entered.wait(5)
        second = pool.submit(api.post, path, json=body)
        release.set()
        original = first.result()
        assert original.status_code == 200
        assert second.result().json() == original.json()


@pytest.mark.parametrize(("name", "root", "status"), [
    ("another-model", MODEL_NAME, 503),
    (MODEL_NAME, "other-checkpoint", 503),
    (MODEL_NAME, MODEL_NAME, 200),
])
def test_readiness_verifies_backend(api, monkeypatch, tmp_path, name, root, status):
    assert api.get("/healthz").status_code == 200
    monkeypatch.setattr("deploy.franka_server.MODEL_DIR", str(tmp_path / MODEL_NAME))
    descriptor = {"id": name, "root": str(tmp_path / root)}
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: json_stream({"data": [descriptor]}))
    assert api.get("/readyz").status_code == status
