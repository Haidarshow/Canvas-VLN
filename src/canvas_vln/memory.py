from __future__ import annotations

import copy

import numpy as np
from PIL import Image

from .canvas import draw_execution_trajectory
from .geometry import project_world_points, visibility_mask
from .records import ExecutionRecord, MemorySegment, MemoryTrace, Observation


class AnalyticTMV:
    def __init__(
        self,
        max_points: int = 8,
        max_same_direction_yaw_deg: float = 75.0,
        margin_px: int = 8,
        depth_tol_m: float = 0.35,
    ) -> None:
        self.max_points = max_points
        self.max_same_direction_yaw_deg = max_same_direction_yaw_deg
        self.margin_px = margin_px
        self.depth_tol_m = depth_tol_m

    def event(
        self,
        segment: MemorySegment,
        candidate_uv: np.ndarray | None,
        visible: bool | None,
        same_direction_yaw_deg: float,
    ) -> str | None:
        if abs(same_direction_yaw_deg) >= self.max_same_direction_yaw_deg:
            return "large_turn"
        if candidate_uv is not None and len(segment.points_uv) >= self.max_points:
            return "point_budget"
        if candidate_uv is not None and not visible:
            return "out_of_view"
        return None


def format_turn_transition(yaw_deg: float, quantum_deg: int = 15) -> str | None:
    angle = round(abs(yaw_deg) / quantum_deg) * quantum_deg
    if angle < quantum_deg:
        return None
    direction = "left" if yaw_deg > 0.0 else "right"
    return f"Turned {direction} about {angle} degrees"


def _rgb_image(value: str | np.ndarray) -> Image.Image:
    if isinstance(value, str):
        return Image.open(value).convert("RGB")
    return Image.fromarray(value).convert("RGB")


def _depth_array(value: str | np.ndarray) -> np.ndarray:
    if isinstance(value, str):
        return np.load(value)
    return value


class ExecutionTrajectoryMemory:
    def __init__(
        self,
        K: np.ndarray,
        tmv: AnalyticTMV,
        max_images: int = 8,
        sample_spacing_m: float = 1.0,
        mode: str = "getm",
    ) -> None:
        self.K = K
        self.tmv = tmv
        self.max_images = max_images
        self.sample_spacing_m = sample_spacing_m
        self.mode = mode
        self.trace = MemoryTrace()
        self._distance_since_point_m = 0.0
        self._same_direction_yaw_deg = 0.0

    @staticmethod
    def _segment(observation: Observation) -> MemorySegment:
        return MemorySegment(
            anchor_frame_id=observation.frame_id,
            anchor_rgb=observation.rgb.copy(),
            anchor_depth=observation.depth_m.copy(),
            T_wc_anchor=observation.T_wc.copy(),
            position_w_anchor=observation.position_w.copy(),
            yaw_deg_anchor=observation.yaw_deg,
        )

    @property
    def active(self) -> MemorySegment:
        return self.trace.segments[self.trace.active_index]

    def reset(self, observation: Observation) -> None:
        self.trace = MemoryTrace([self._segment(observation)], 0)
        self._distance_since_point_m = 0.0
        self._same_direction_yaw_deg = 0.0

    def _update_yaw(self, delta_deg: float) -> None:
        if delta_deg == 0.0:
            return
        if self._same_direction_yaw_deg == 0.0 or np.sign(delta_deg) == np.sign(
            self._same_direction_yaw_deg
        ):
            self._same_direction_yaw_deg += delta_deg
        else:
            self._same_direction_yaw_deg = delta_deg

    def update(
        self,
        execution: ExecutionRecord,
        observation_after: Observation,
    ) -> None:
        self._update_yaw(execution.yaw_delta_deg)
        self._distance_since_point_m += execution.translation_m
        if self._distance_since_point_m + 1e-6 < self.sample_spacing_m:
            return

        point_w = np.asarray(execution.position_after_w, dtype=np.float64)[None]
        uv, z = project_world_points(point_w, self.active.T_wc_anchor, self.K)
        visible = bool(
            visibility_mask(
                uv,
                z,
                _depth_array(self.active.anchor_depth),
                self.tmv.margin_px,
                self.tmv.depth_tol_m,
            )[0]
        )
        candidate_uv = np.rint(uv[0]).astype(np.int64)
        event = self.tmv.event(
            self.active,
            candidate_uv,
            visible,
            self._same_direction_yaw_deg,
        )
        if event is not None:
            self.commit(observation_after, event)
            return

        self.active.points_uv.append(tuple(candidate_uv.tolist()))
        self._distance_since_point_m = max(
            0.0,
            self._distance_since_point_m - self.sample_spacing_m,
        )
        self._trim_visible_segments()

    def finalize_turn(self, observation: Observation) -> bool:
        old_anchor_frame_id = self.active.anchor_frame_id
        turn_delta_deg = self._same_direction_yaw_deg
        if turn_delta_deg == 0.0:
            return False
        event = self.tmv.event(
            self.active,
            candidate_uv=None,
            visible=None,
            same_direction_yaw_deg=turn_delta_deg,
        )
        if self.active.anchor_frame_id == 0 and not self.active.points_uv:
            self.commit(observation, "initial_turn", turn_delta_deg)
        elif event == "large_turn":
            self.commit(observation, event, turn_delta_deg)
        self._same_direction_yaw_deg = 0.0
        return self.active.anchor_frame_id != old_anchor_frame_id

    def commit(
        self,
        observation: Observation,
        reason: str,
        turn_delta_deg: float | None = None,
    ) -> None:
        old = self.active
        if old.points_uv or old.anchor_frame_id == 0:
            old.committed = True
            old.commit_reason = reason
            yaw_delta = turn_delta_deg
            if yaw_delta is None:
                yaw_delta = (
                    observation.yaw_deg - old.yaw_deg_anchor + 180.0
                ) % 360.0 - 180.0
            old.transition_after = format_turn_transition(yaw_delta)
            self.trace.segments.append(self._segment(observation))
            self.trace.active_index = len(self.trace.segments) - 1
        else:
            self.trace.segments[self.trace.active_index] = self._segment(observation)
        self._distance_since_point_m = 0.0
        self._same_direction_yaw_deg = 0.0
        self._trim_visible_segments()

    def _trim_visible_segments(self) -> None:
        visible = [
            segment
            for segment in self.trace.segments
            if segment.points_uv
            or (segment.anchor_frame_id == 0 and segment.committed)
        ]
        overflow = len(visible) - self.max_images
        while overflow > 0:
            drop_index = next(
                index
                for index, segment in enumerate(self.trace.segments)
                if segment.committed
                and (segment.points_uv or segment.anchor_frame_id == 0)
            )
            del self.trace.segments[drop_index]
            self.trace.active_index -= 1
            overflow -= 1

    def snapshot(self) -> MemoryTrace:
        segments = [
            copy.deepcopy(segment)
            for segment in self.trace.segments
            if segment.points_uv
            or (segment.anchor_frame_id == 0 and segment.committed)
        ][-self.max_images :]
        active_index = None
        if segments and not segments[-1].committed:
            active_index = len(segments) - 1
        return MemoryTrace(segments, active_index)


def render_segment(
    segment: MemorySegment,
    mode: str,
    style: dict,
) -> Image.Image:
    image = _rgb_image(segment.anchor_rgb)
    if mode == "getm":
        return draw_execution_trajectory(image, segment.points_uv, style)
    if mode == "raw":
        return image
    raise ValueError(mode)


def build_memory_content(
    trace: MemoryTrace,
    mode: str,
    style: dict,
) -> list[dict]:
    content: list[dict] = []
    for segment in trace.segments:
        if segment.anchor_frame_id == 0:
            content.append({"type": "text", "text": "Start observation:"})
        content.append(
            {"type": "image", "image": render_segment(segment, mode, style)}
        )
        if mode == "getm" and segment.transition_after is not None:
            content.append({"type": "text", "text": segment.transition_after})
    return content
