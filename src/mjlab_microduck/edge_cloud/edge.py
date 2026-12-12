"""Network worker and main-thread executor. Never mutate MuJoCo from the worker."""
import base64
from contextlib import contextmanager
from io import BytesIO
import json
import logging
from queue import Empty, Queue
import threading
import time
from uuid import uuid4

from PIL import Image
from websockets.sync.client import connect

from .protocol import Decision, Observation

logger = logging.getLogger(__name__)


class Transport:
    def __init__(self, url):
        self.url = url
        self.outgoing = Queue(maxsize=8)
        self.incoming = Queue(maxsize=8)
        self.connected = threading.Event()
        self.stopped = threading.Event()
        self.socket = None
        self.thread = threading.Thread(target=self.run, daemon=True, name="planner-network")
        self.thread.start()

    def run(self):
        while not self.stopped.is_set():
            try:
                with connect(self.url, open_timeout=3, close_timeout=1,
                             max_size=3_000_000, ping_interval=5, ping_timeout=5) as ws:
                    self.socket = ws
                    self.connected.set()
                    while not self.stopped.is_set():
                        try:
                            msg = self.outgoing.get(timeout=0.1)
                        except Empty:
                            # Check for closure even when the robot is idle.
                            try:
                                ws.recv(timeout=0.01)
                            except TimeoutError:
                                pass
                            continue
                        if msg["type"] == "observation":
                            image = msg.pop("_rgb")
                            stream = BytesIO()
                            Image.fromarray(image).save(stream, format="JPEG", quality=75)
                            msg["image_jpeg_b64"] = base64.b64encode(stream.getvalue()).decode("ascii")
                        ws.send(json.dumps(msg))
                        if msg["type"] == "observation":
                            self.incoming.put(json.loads(ws.recv(timeout=28)), timeout=1)
            except Exception as exc:
                logger.warning("Planner connection interrupted (%s)", type(exc).__name__)
            finally:
                self.connected.clear()
                self.socket = None
            self.stopped.wait(1)

    def close(self):
        self.stopped.set()
        if self.socket is not None:
            self.socket.close()
        self.thread.join(timeout=4)


class Executor:
    def __init__(self, policy, task, transport, max_age_s=30):
        self.policy, self.task, self.transport = policy, task, transport
        self.max_age_s = max_age_s
        self.session = uuid4().hex
        self.task_id = uuid4().hex
        self.pending = None
        self.active = None
        self.previous = None
        self.enabled = True
        self.next_observation = 0.0
        self.last_frame_time = None
        self.policy.set_vel_cmd(0, 0, 0)

    def status(self, command, status, **extra):
        result = {"type": "action_status", "session_id": self.session,
                  "task_id": self.task_id, "command_id": command,
                  "status": status, **extra}
        self.previous = result
        if not self.transport.outgoing.full():
            self.transport.outgoing.put_nowait(result)
        print(f"[planner] {status} {command} {extra}")

    def cancel(self):
        if not self.enabled:
            return
        self.enabled = False
        self.pending = None
        self.policy.set_vel_cmd(0, 0, 0)
        if self.active:
            self.status(self.active[0].command_id, "cancelled")
        self.active = None
        print("[planner] Manual takeover. Automatic control disabled until restart.")

    def limits(self):
        p = self.policy
        return {"vx_mps": [p.vel_min_x, p.vel_max_x],
                "vy_mps": [p.vel_min_y, p.vel_max_y],
                "yaw_rate_rps": [-p.vel_max_ang, p.vel_max_ang],
                "duration_s": [0, 2], "actions": ["move", "stop", "wait"]}

    def accept(self, message, sim_time, now):
        if self.pending is None:
            return
        observation_id, sent_at = self.pending
        if message.get("type") == "error":
            self.pending = None
            self.next_observation = now + 2
            print("[planner] Planning failed", message.get("error"))
            return
        try:
            decision = Decision.model_validate(message)
            if (decision.session_id, decision.task_id, decision.observation_id) != (
                    self.session, self.task_id, observation_id):
                return
            self.pending = None
            if now - sent_at > self.max_age_s:
                raise ValueError("stale observation")
            action = decision.action
            for name in ("vx_mps", "vy_mps", "yaw_rate_rps"):
                low, high = self.limits()[name]
                if not low <= getattr(action, name) <= high:
                    raise ValueError(f"outside policy limits: {name}")
            self.policy.set_vel_cmd(action.vx_mps, action.vy_mps, action.yaw_rate_rps)
            self.active = (decision, sim_time + (0 if action.name == "stop" else action.duration_s),
                           now, sim_time)
            self.status(decision.command_id, "accepted")
        except Exception as exc:
            self.pending = None
            self.next_observation = now + 2
            self.status(message.get("command_id", "unknown"), "rejected", reason=str(exc))

    def tick(self, sim_time, frame, state):
        if not self.enabled:
            return
        now = time.monotonic()
        if self.active:
            decision, deadline, started, start_sim = self.active
            disconnected = not self.transport.connected.is_set()
            # Wall-clock watchdog also stops a motion if simulation stalls.
            expired = now - started > decision.action.duration_s + 1
            if sim_time >= deadline or disconnected or expired:
                self.policy.set_vel_cmd(0, 0, 0)
                self.status(decision.command_id, "cancelled" if disconnected or expired else "completed",
                            sim_elapsed_s=sim_time - start_sim, measured_state=state)
                self.active = None
                self.last_frame_time = sim_time
                if decision.action.task_complete:
                    self.enabled = False
                    return
        while not self.transport.incoming.empty():
            self.accept(self.transport.incoming.get_nowait(), sim_time, now)
        if self.pending and now - self.pending[1] > self.max_age_s:
            self.pending = None
            self.next_observation = now + 2
        if (self.active or self.pending or frame is None or now < self.next_observation
                or not self.transport.connected.is_set() or self.transport.outgoing.full()):
            return
        if self.last_frame_time is not None and frame.time_s <= self.last_frame_time:
            return
        if sim_time - frame.time_s > 0.5 or sim_time < frame.time_s:
            return
        obs_id = uuid4().hex
        obs = Observation(session_id=self.session, task_id=self.task_id, observation_id=obs_id,
                          task=self.task, sim_time_s=frame.time_s, image_jpeg_b64="",
                          state=state, capabilities=self.limits(), previous_result=self.previous)
        message = obs.model_dump()
        message["_rgb"] = frame.rgb.copy()
        self.transport.outgoing.put_nowait(message)
        self.pending = (obs_id, now)
        self.last_frame_time = frame.time_s


@contextmanager
def planner_control(args, policy):
    if not args.planner_url:
        yield None
        return
    transport = Transport(args.planner_url)
    executor = Executor(policy, args.task, transport, args.planner_max_age)
    try:
        yield executor
    finally:
        executor.cancel()
        transport.close()
