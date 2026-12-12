"""Versioned wire models. All motion uses the policy's body frame."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Action(WireModel):
    name: Literal["move", "stop", "wait"]
    vx_mps: float = 0
    vy_mps: float = 0
    yaw_rate_rps: float = 0
    duration_s: float = Field(default=0.5, gt=0, le=2)
    task_complete: bool = False

    @model_validator(mode="after")
    def stationary(self):
        if self.name != "move" and any((self.vx_mps, self.vy_mps, self.yaw_rate_rps)):
            raise ValueError("stop/wait must have zero velocity")
        if self.task_complete and self.name != "stop":
            raise ValueError("task_complete requires stop")
        return self


class Observation(WireModel):
    type: Literal["observation"] = "observation"
    protocol_version: Literal[1] = 1
    session_id: str
    task_id: str
    observation_id: str
    task: str = Field(min_length=1, max_length=4000)
    sim_time_s: float
    image_jpeg_b64: str = Field(max_length=2_000_000)
    state: dict
    capabilities: dict
    previous_result: dict | None = None


class Decision(WireModel):
    type: Literal["action"] = "action"
    protocol_version: Literal[1] = 1
    session_id: str
    task_id: str
    observation_id: str
    command_id: str
    action: Action
