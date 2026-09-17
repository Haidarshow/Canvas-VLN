from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from itertools import islice

import numpy as np
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

from .canvas import CanvasLayout, canvas_to_rgb
from .geometry import pixel_to_world, signed_yaw_delta_deg
from .records import ExecutionRecord, ExecutionResult, Observation, TrajectoryPrediction


class HabitatAction(IntEnum):
    STOP = 0
    FORWARD = 1
    LEFT = 2
    RIGHT = 3


DEPTH_WINDOW_SIZES = (3, 5, 7)
MAX_SNAP_DISTANCE_M = 0.5
MAX_SNAP_VERTICAL_M = 0.35
MAX_GEODESIC_RATIO = 2.0
MAX_GEODESIC_SLACK_M = 0.5


@dataclass
class ProjectionResult:
    waypoints_world: list[np.ndarray]
    source_indices: list[int]
    depth_windows: list[int]
    skipped_indices: list[int]
    first_invalid: bool


@dataclass
class WaypointValidationResult:
    waypoints_world: list[np.ndarray]
    rejected: list[dict]
    first_invalid_reason: str | None


def prediction_turn_angle(prediction: TrajectoryPrediction, turn_angle_deg: float) -> float:
    sign = 1.0 if prediction.turn_direction == "left" else -1.0
    return sign * prediction.turn_steps * turn_angle_deg


def turn_actions(angle_deg: float, turn_angle_deg: float) -> list[int]:
    action = HabitatAction.LEFT if angle_deg > 0.0 else HabitatAction.RIGHT
    return [int(action)] * round(abs(angle_deg) / turn_angle_deg)


def recover_depth_pixel(
    pixel: np.ndarray,
    depth_m: np.ndarray,
) -> tuple[np.ndarray | None, int | None]:
    u, v = pixel
    if np.isfinite(depth_m[v, u]) and depth_m[v, u] > 0.0:
        return pixel, 1
    height, width = depth_m.shape
    for window_size in DEPTH_WINDOW_SIZES:
        radius = window_size // 2
        x0 = max(0, u - radius)
        x1 = min(width, u + radius + 1)
        y0 = max(0, v - radius)
        y1 = min(height, v + radius + 1)
        patch = depth_m[y0:y1, x0:x1]
        valid_yx = np.argwhere(np.isfinite(patch) & (patch > 0.0))
        if len(valid_yx) == 0:
            continue
        valid_depth = patch[valid_yx[:, 0], valid_yx[:, 1]]
        median_depth = np.median(valid_depth)
        selected = valid_yx[np.argmin(np.abs(valid_depth - median_depth))]
        return np.array([x0 + selected[1], y0 + selected[0]]), window_size
    return None, None


def pixel_trajectory_to_world(
    points_canvas: list[tuple[int, int]],
    depth_m: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    layout: CanvasLayout,
) -> ProjectionResult:
    points_rgb = canvas_to_rgb(np.asarray(points_canvas), layout)
    pixels = np.rint(points_rgb).astype(np.int64)
    recovered_pixels = []
    source_indices = []
    depth_windows = []
    skipped_indices = []
    for index, pixel in enumerate(pixels):
        recovered, window_size = recover_depth_pixel(pixel, depth_m)
        if recovered is None:
            skipped_indices.append(index)
            continue
        recovered_pixels.append(recovered)
        source_indices.append(index)
        depth_windows.append(window_size)
    waypoints = []
    if recovered_pixels:
        recovered_uv = np.asarray(recovered_pixels, dtype=np.float64)
        waypoints = list(pixel_to_world(recovered_uv, depth_m, K, T_wc))
    return ProjectionResult(
        waypoints,
        source_indices,
        depth_windows,
        skipped_indices,
        0 in skipped_indices,
    )


def validate_waypoints(
    projection: ProjectionResult,
    current_position_w: np.ndarray,
    sim,
) -> WaypointValidationResult:
    accepted = []
    rejected = []
    anchor = np.asarray(current_position_w)
    for source_index, waypoint in zip(
        projection.source_indices,
        projection.waypoints_world,
    ):
        raw_goal = np.asarray(waypoint)
        goal = raw_goal
        snapped = False
        if not sim.pathfinder.is_navigable(goal):
            goal = np.asarray(sim.pathfinder.snap_point(goal))
            snapped = True
        reason = None
        if not np.isfinite(goal).all() or not sim.pathfinder.is_navigable(goal):
            reason = "snap failed"
        elif snapped and abs(goal[1] - raw_goal[1]) > MAX_SNAP_VERTICAL_M:
            reason = "snap vertical offset"
        elif snapped and np.linalg.norm(goal - raw_goal) > MAX_SNAP_DISTANCE_M:
            reason = "snap offset"
        else:
            euclidean = float(np.linalg.norm(goal - anchor))
            geodesic = float(sim.geodesic_distance(anchor, goal))
            if not np.isfinite(geodesic):
                reason = "unreachable"
            elif geodesic > (
                MAX_GEODESIC_RATIO * euclidean + MAX_GEODESIC_SLACK_M
            ):
                reason = "geodesic detour"
        if reason is not None:
            rejected.append({"index": source_index, "reason": reason})
            continue
        accepted.append(goal)
        anchor = goal
    first_invalid_reason = next(
        (item["reason"] for item in rejected if item["index"] == 0), None
    )
    return WaypointValidationResult(accepted, rejected, first_invalid_reason)


def execution_action_iterator(
    waypoints_world: list[np.ndarray],
    sim,
    forward_budget: int,
) -> Iterator[int]:
    follower = ShortestPathFollower(sim, 0.25, False)
    forward_count = 0
    for waypoint in waypoints_world:
        goal = np.asarray(waypoint)
        action = follower.get_next_action(goal)
        while action != HabitatAction.STOP and forward_count < forward_budget:
            action = int(action)
            yield action
            if action == HabitatAction.FORWARD:
                forward_count += 1
            if forward_count < forward_budget:
                action = follower.get_next_action(goal)
        if forward_count >= forward_budget:
            break


def execute_prediction(
    prediction: TrajectoryPrediction,
    observation: Observation,
    env,
    memory,
    observation_builder,
    K: np.ndarray,
    layout: CanvasLayout,
    action_cfg: dict,
    vlm_call_id: int,
    action_budget: int,
    turn_angle_override_deg: float | None = None,
) -> ExecutionResult:
    if not prediction.valid:
        return ExecutionResult([], observation, False, True)
    controller_stats = {}
    if prediction.kind == "trajectory":
        projection = pixel_trajectory_to_world(
            prediction.points_canvas,
            observation.depth_m,
            K,
            observation.T_wc,
            layout,
        )
        controller_stats = {
            "depth_windows": projection.depth_windows,
            "depth_recovered_points": sum(
                window_size > 1 for window_size in projection.depth_windows
            ),
            "depth_skipped_indices": projection.skipped_indices,
            "first_waypoint_skipped": projection.first_invalid,
        }
        if not projection.waypoints_world:
            return ExecutionResult(
                [], observation, False, False,
                "no projectable waypoint", controller_stats,
            )
        validation = validate_waypoints(
            projection,
            observation.position_w,
            env._env.sim,
        )
        controller_stats["waypoint_rejections"] = validation.rejected
        if validation.first_invalid_reason is not None:
            controller_stats["first_waypoint_skipped"] = True
        if not validation.waypoints_world:
            return ExecutionResult(
                [], observation, False, False,
                "no safe waypoint", controller_stats,
            )
        actions = execution_action_iterator(
            validation.waypoints_world,
            env._env.sim,
            action_cfg["forward_budget"],
        )
    elif prediction.kind == "turn":
        angle = turn_angle_override_deg
        if angle is None:
            angle = prediction_turn_angle(prediction, action_cfg["turn_angle_deg"])
        actions = iter(turn_actions(angle, action_cfg["turn_angle_deg"]))
    else:
        actions = iter([int(HabitatAction.STOP)])

    records: list[ExecutionRecord] = []
    current = observation
    done = False
    for action in islice(actions, action_budget):
        if (
            records
            and records[-1].action in (HabitatAction.LEFT, HabitatAction.RIGHT)
            and action != records[-1].action
        ):
            memory.finalize_turn(current)
        raw_observation, _, done, info = env.step(action)
        observation_after = observation_builder(raw_observation, current.frame_id + 1)
        record = ExecutionRecord(
            action=action,
            position_before_w=current.position_w.copy(),
            position_after_w=observation_after.position_w.copy(),
            yaw_before_deg=current.yaw_deg,
            yaw_after_deg=observation_after.yaw_deg,
            translation_m=float(
                np.linalg.norm(observation_after.position_w - current.position_w)
            ),
            yaw_delta_deg=signed_yaw_delta_deg(
                current.yaw_deg,
                observation_after.yaw_deg,
            ),
            collision=bool(info["collisions"]["is_collision"]),
            vlm_call_id=vlm_call_id,
        )
        records.append(record)
        if action != HabitatAction.STOP:
            memory.update(record, observation_after)
        current = observation_after
        if done:
            break
    if records and records[-1].action in (HabitatAction.LEFT, HabitatAction.RIGHT):
        memory.finalize_turn(current)
    if prediction.kind == "trajectory" and not records:
        return ExecutionResult(
            [], current, False, False,
            "zero-action trajectory", controller_stats,
        )
    return ExecutionResult(
        records,
        current,
        prediction.kind == "stop",
        False,
        None,
        controller_stats,
    )
