"""Protocol, execution boundaries and a real localhost WebSocket round trip."""
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError
import uvicorn
from fastapi.testclient import TestClient

from mjlab_microduck.edge_cloud.edge import Executor, Transport
from mjlab_microduck.edge_cloud.protocol import Action, Decision
from mjlab_microduck.edge_cloud.server import MockBackend, create_app


class Policy:
    vel_min_x = vel_min_y = -0.2
    vel_max_x = vel_max_y = 0.2
    vel_max_ang = 1.0

    def set_vel_cmd(self, *velocity):
        self.velocity = velocity


def decision(executor, **action):
    return Decision(session_id=executor.session, task_id=executor.task_id,
                    observation_id="obs", command_id="cmd", action=Action(**action)).model_dump()


def executor():
    from queue import Queue
    transport = SimpleNamespace(outgoing=Queue(8), incoming=Queue(8), connected=threading.Event())
    transport.connected.set()
    return Executor(Policy(), "move", transport)


@pytest.mark.parametrize("payload", [
    {"name": "jump"}, {"name": "move", "duration_s": 3},
    {"name": "move", "vx_mps": float("nan")},
    {"name": "stop", "vx_mps": 0.1}, {"name": "move", "task_complete": True},
])
def test_bad_actions(payload):
    with pytest.raises(ValidationError):
        Action(**payload)


def test_bounds_expiry_disconnect_and_takeover():
    ex = executor()
    now = time.monotonic()
    ex.pending = ("obs", now)
    ex.accept(decision(ex, name="move", vx_mps=9), 0, now)
    assert ex.policy.velocity == (0, 0, 0)
    assert ex.previous["status"] == "rejected"
    ex.pending = ("obs", now - 31)
    ex.accept(decision(ex, name="move", vx_mps=0.1), 0, now)
    assert ex.active is None
    ex.pending = ("obs", now)
    ex.accept(decision(ex, name="move", vx_mps=0.1), 0, now)
    assert ex.policy.velocity[0] == 0.1
    ex.transport.connected.clear()
    ex.tick(0.1, None, {})
    assert ex.policy.velocity == (0, 0, 0)
    assert ex.previous["status"] == "cancelled"
    ex.pending = ("obs", now)
    ex.cancel()
    ex.transport.incoming.put(decision(ex, name="move", vx_mps=0.1))
    ex.tick(0.2, None, {})
    assert not ex.enabled
    assert ex.policy.velocity == (0, 0, 0)


def test_mismatched_response_and_sim_deadline():
    ex = executor()
    now = time.monotonic()
    ex.pending = ("other", now)
    ex.accept(decision(ex, name="move", vx_mps=0.1), 0, now)
    assert ex.active is None
    assert ex.pending[0] == "other"
    ex.pending = ("obs", now)
    ex.accept(decision(ex, name="move", vx_mps=0.1, duration_s=0.5), 1, now)
    ex.tick(1.4, None, {})
    assert ex.active is not None
    ex.tick(1.5, None, {})
    assert ex.active is None
    assert ex.previous["status"] == "completed"


def test_real_websocket_mock_closed_loop():
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(MockBackend()), host="127.0.0.1",
                                          port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    transport = Transport(f"ws://127.0.0.1:{port}/ws/robot")
    ex = Executor(Policy(), "move then stop", transport)
    moved = False
    try:
        deadline = time.monotonic() + 8
        sim_time = 0
        while time.monotonic() < deadline and ex.enabled:
            frame = SimpleNamespace(time_s=sim_time, rgb=np.zeros((32, 32, 3), dtype=np.uint8))
            ex.tick(sim_time, frame, {"measured_velocity": [0, 0, 0]})
            moved |= ex.policy.velocity[0] > 0
            sim_time += 0.02
            time.sleep(0.01)
        assert moved
        assert not ex.enabled
        assert ex.policy.velocity == (0, 0, 0)
        assert ex.previous["status"] == "completed"
    finally:
        transport.close()
        server.should_exit = True
        thread.join(timeout=4)


def test_planning_failure_returns_error_without_secrets():
    class FailingBackend:
        async def plan(self, obs):
            raise RuntimeError("secret-provider-body")

    from mjlab_microduck.edge_cloud.protocol import Observation
    obs = Observation(session_id="s", task_id="t", observation_id="o", task="stop",
                      sim_time_s=0, image_jpeg_b64="", state={}, capabilities={})
    with TestClient(create_app(FailingBackend())) as client:
        assert client.get("/health").json()["status"] == "ok"
        with client.websocket_connect("/ws/robot") as ws:
            ws.send_json(obs.model_dump())
            assert ws.receive_json() == {"type": "error", "error": "RuntimeError"}


def test_openai_compatible_image_request(monkeypatch):
    import asyncio
    import httpx
    from mjlab_microduck.edge_cloud.protocol import Observation
    from mjlab_microduck.edge_cloud.server import OpenAICompatibleBackend

    client_class = httpx.AsyncClient

    def handler(request):
        import json
        body = json.loads(request.content)
        assert str(request.url) == "https://example.test/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert body["messages"][1]["content"][1]["image_url"]["url"].endswith("YWJj")
        return httpx.Response(200, json={"choices": [{"message": {
            "content": '{"name":"stop","task_complete":true}'}}]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_class(
        transport=httpx.MockTransport(handler), **kwargs))
    backend = OpenAICompatibleBackend({"api_key": "test-key", "base_url": "https://example.test/v1",
                                       "model": "test", "supports_images": True})
    obs = Observation(session_id="s", task_id="t", observation_id="o", task="stop",
                      sim_time_s=0, image_jpeg_b64="YWJj", state={}, capabilities={})
    assert asyncio.run(backend.plan(obs)).task_complete
