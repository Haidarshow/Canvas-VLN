from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


TrajectoryKind = Literal["trajectory", "turn", "stop"]
TargetKind = Literal["trajectory", "turn", "stop", "unprojectable_forward"]
TargetSource = Literal[
    "future_trajectory",
    "near_field_forward",
    "expert_turn",
    "expert_stop",
    "unprojectable_forward",
]


@dataclass
class Observation:
    rgb: np.ndarray
    depth_m: np.ndarray
    T_wc: np.ndarray
    position_w: np.ndarray
    yaw_deg: float
    frame_id: int


@dataclass
class ObservationRef:
    rgb_path: str
    depth_path: str
    T_wc: np.ndarray
    position_w: np.ndarray
    yaw_deg: float
    frame_id: int


@dataclass
class EpisodeTrace:
    dataset: str
    split: str
    scene_id: str
    episode_id: str
    instruction: str
    observations: dict[int, ObservationRef]
    memory_snapshots: dict[int, "MemoryTrace"]
    poses_w: np.ndarray
    yaw_deg: np.ndarray
    actions: np.ndarray
    decision_steps: np.ndarray
    reference_path_w: np.ndarray


@dataclass
class MemorySegment:
    anchor_frame_id: int
    anchor_rgb: str | np.ndarray
    anchor_depth: str | np.ndarray
    T_wc_anchor: np.ndarray
    position_w_anchor: np.ndarray
    yaw_deg_anchor: float
    points_uv: list[tuple[int, int]] = field(default_factory=list)
    transition_after: str | None = None
    commit_reason: str | None = None
    committed: bool = False


@dataclass
class MemoryTrace:
    segments: list[MemorySegment] = field(default_factory=list)
    active_index: int | None = None


@dataclass
class TrajectoryTarget:
    kind: TargetKind
    points_canvas: list[tuple[int, int]]
    turn_deg: float | None
    text: str
    source: TargetSource


@dataclass
class TrajectoryPrediction:
    kind: TrajectoryKind | None
    points_canvas: list[tuple[int, int]]
    raw_text: str
    valid: bool
    turn_direction: Literal["left", "right"] | None = None
    turn_steps: int = 0
    parse_recovered: bool = False


@dataclass
class ExecutionRecord:
    action: int
    position_before_w: np.ndarray
    position_after_w: np.ndarray
    yaw_before_deg: float
    yaw_after_deg: float
    translation_m: float
    yaw_delta_deg: float
    collision: bool
    vlm_call_id: int


@dataclass
class ExecutionResult:
    records: list[ExecutionRecord]
    final_observation: Observation
    stopped: bool
    invalid: bool
    replan_reason: str | None = None
    controller_stats: dict = field(default_factory=dict)
