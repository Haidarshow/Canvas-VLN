from __future__ import annotations

import argparse
import gzip
import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from habitat import Env
from habitat.config import read_write
from habitat.config.default import get_agent_config
from habitat.config.default_structured_configs import CollisionsMeasurementConfig
from PIL import Image
from scipy.spatial.distance import cdist

from .canvas import CanvasLayout
from .habitat_runtime import build_habitat_config, observation_from_habitat
from .config import load_config, save_run_config
from .geometry import camera_intrinsics
from .memory import AnalyticTMV, ExecutionTrajectoryMemory
from .controller import execute_prediction, prediction_turn_angle
from .records import TrajectoryPrediction
from .rollout_audit import PolicyRolloutAudit
from .turn_state import ShortHorizonTurnTrace, TurnCycleProposal, TurnCycleVerifier


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def dtw_distance(reference_path: np.ndarray, executed_path: np.ndarray) -> float:
    distances = cdist(executed_path, reference_path)
    cost = np.full(distances.shape, np.inf, dtype=np.float64)
    cost[0, 0] = distances[0, 0]
    for i in range(len(executed_path)):
        for j in range(len(reference_path)):
            if i == 0 and j == 0:
                continue
            previous = []
            if i > 0:
                previous.append(cost[i - 1, j])
            if j > 0:
                previous.append(cost[i, j - 1])
            if i > 0 and j > 0:
                previous.append(cost[i - 1, j - 1])
            cost[i, j] = distances[i, j] + min(previous)
    return float(cost[-1, -1])


def consecutive_unique_positions(path: np.ndarray) -> np.ndarray:
    if len(path) < 2:
        return path
    keep = np.ones(len(path), dtype=bool)
    keep[1:] = np.any(path[1:] != path[:-1], axis=1)
    return path[keep]


def load_ndtw_ground_truth(cfg: dict, split: str) -> dict:
    suffix = "_guide_gt.json.gz" if cfg["dataset"] == "rxr" else "_gt.json.gz"
    path = Path(cfg["annotation_dir"]) / split / f"{split}{suffix}"
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def compute_episode_metrics(
    reference_path: np.ndarray,
    executed_path: np.ndarray,
    geodesic_goal_distances: np.ndarray,
    success_radius_m: float,
    stopped: bool = True,
) -> dict[str, float | bool]:
    trajectory_length = path_length(executed_path)
    shortest_distance = float(geodesic_goal_distances[0])
    navigation_error = float(geodesic_goal_distances[-1])
    geodesic_valid = bool(np.isfinite(shortest_distance) and np.isfinite(navigation_error))
    oracle_success = float(geodesic_goal_distances.min() < success_radius_m)
    success = float(stopped and navigation_error < success_radius_m)
    spl = 0.0 if success == 0.0 else shortest_distance / max(shortest_distance, trajectory_length)
    ndtw_path = consecutive_unique_positions(executed_path)
    ndtw = np.exp(
        -dtw_distance(reference_path, ndtw_path)
        / (success_radius_m * len(reference_path))
    )
    return {
        "tl": trajectory_length,
        "ne": navigation_error,
        "os": oracle_success,
        "sr": success,
        "spl": float(spl),
        "ndtw": float(ndtw),
        "sdtw": float(success * ndtw),
        "geodesic_valid": geodesic_valid,
    }


def summarize_episode_metrics(rows: list[dict]) -> dict[str, float | int]:
    valid = [row for row in rows if row["geodesic_valid"]]
    return {
        "tl": float(np.mean([row["tl"] for row in rows])),
        "ne": float(np.mean([row["ne"] for row in valid])),
        "os": float(np.mean([row["os"] for row in rows])),
        "sr": float(np.mean([row["sr"] for row in rows])),
        "spl": float(np.mean([row["spl"] for row in rows])),
        "ndtw": float(np.mean([row["ndtw"] for row in rows])),
        "sdtw": float(np.mean([row["sdtw"] for row in rows])),
        "geodesic_valid_episodes": len(valid),
        "geodesic_invalid_episodes": len(rows) - len(valid),
    }


def classify_episode_failure(
    failure: str | None,
    invalid: bool,
    stopped: bool,
    success: float,
    action_count: int,
    max_actions: int,
) -> str:
    if invalid:
        return failure or "none"
    if failure == "turn cycle safety stop" and not success:
        return failure
    if stopped:
        return "none" if success else "premature stop"
    if action_count >= max_actions:
        return "action limit"
    return "none"


REPLAN_FEEDBACK = {
    "parse": (
        "The previous output could not be parsed. Return exactly one valid "
        "trajectory list, TURN_LEFT n, TURN_RIGHT n, or STOP."
    ),
    "no projectable waypoint": (
        "None of the previous trajectory points had usable local depth. "
        "Choose different visible ground points, or predict a turn."
    ),
    "no safe waypoint": (
        "All previous trajectory points failed local navigation geometry checks. "
        "Choose a different visible navigable trajectory, or predict a turn."
    ),
    "zero-action trajectory": (
        "The previous trajectory produced no movement. Choose farther visible "
        "ground points, or predict a turn."
    ),
}


class HabitatAdapter:
    def __init__(self, env: Env) -> None:
        self._env = env

    def step(self, action: int):
        observation = self._env.step(action)
        return (
            observation,
            0.0,
            self._env.episode_over,
            self._env.get_metrics(),
        )


def _build_memory(camera_cfg: dict) -> ExecutionTrajectoryMemory:
    memory_cfg = camera_cfg["memory"]
    K = camera_intrinsics(
        camera_cfg["camera"]["width"],
        camera_cfg["camera"]["height"],
        camera_cfg["camera"]["hfov_deg"],
    )
    return ExecutionTrajectoryMemory(
        K,
        AnalyticTMV(
            max_points=memory_cfg["point_budget"],
            max_same_direction_yaw_deg=memory_cfg["same_direction_yaw_deg"],
            margin_px=memory_cfg["margin_px"],
            depth_tol_m=memory_cfg["depth_tolerance_m"],
        ),
        max_images=memory_cfg["max_images"],
        sample_spacing_m=memory_cfg["sample_spacing_m"],
    )


def _rank_context() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world_size > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=6))
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def shard_episodes(
    episodes: list,
    rank: int,
    world_size: int,
    max_episodes: int | None = None,
    subset: list[dict] | None = None,
) -> list:
    if subset is not None:
        selected_keys = {
            (item["scene_id"], str(item["episode_id"])) for item in subset
        }
        selected = [
            episode
            for episode in episodes
            if (
                Path(episode.scene_id).parent.name,
                str(episode.episode_id),
            )
            in selected_keys
        ]
        selected.sort(
            key=lambda episode: (
                Path(episode.scene_id).parent.name,
                str(episode.episode_id),
            )
        )
        return _contiguous_shard(selected, rank, world_size)
    selected = episodes if max_episodes is None else episodes[:max_episodes]
    return selected[rank::world_size]


def _episode_key(episode) -> tuple[str, str]:
    return (
        Path(episode.scene_id).parent.name,
        str(episode.episode_id),
    )


def _contiguous_shard(episodes: list, rank: int, world_size: int) -> list:
    start = rank * len(episodes) // world_size
    end = (rank + 1) * len(episodes) // world_size
    return episodes[start:end]


def _completed_episode_keys(output_dir: Path) -> set[tuple[str, str]]:
    completed = set()
    for path in sorted(output_dir.glob("episodes.rank*.jsonl")):
        completed.update(
            (row["scene_id"], str(row["episode_id"]))
            for row in (
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            )
        )
    return completed


def _resume_episodes(
    episodes: list,
    output_dir: Path,
    rank: int,
    world_size: int,
) -> tuple[list, int, int]:
    completed_keys = _completed_episode_keys(output_dir)
    pending = [
        episode for episode in episodes if _episode_key(episode) not in completed_keys
    ]
    return (
        _contiguous_shard(pending, rank, world_size),
        len(episodes) - len(pending),
        len(pending),
    )


def _memory_record(memory) -> dict:
    return {
        "images": len(memory.segments),
        "points": sum(len(segment.points_uv) for segment in memory.segments),
        "commits": sum(segment.committed for segment in memory.segments),
        "transitions": sum(
            segment.transition_after is not None for segment in memory.segments
        ),
        "segments": [
            {
                "anchor_frame_id": segment.anchor_frame_id,
                "points_uv": [list(point) for point in segment.points_uv],
                "committed": segment.committed,
                "commit_reason": segment.commit_reason,
                "transition_after": segment.transition_after,
            }
            for segment in memory.segments
        ],
    }


def _execution_record(record) -> dict:
    return {
        "action": int(record.action),
        "position_before_w": record.position_before_w.tolist(),
        "position_after_w": record.position_after_w.tolist(),
        "yaw_before_deg": record.yaw_before_deg,
        "yaw_after_deg": record.yaw_after_deg,
        "translation_m": record.translation_m,
        "yaw_delta_deg": record.yaw_delta_deg,
        "collision": record.collision,
        "vlm_call_id": record.vlm_call_id,
    }


def _decision_record(
    call_id,
    observation,
    memory,
    prediction,
    stats,
    short_horizon_turns_deg,
    verifier_proposal,
) -> dict:
    return {
        "call_id": call_id,
        "frame_id": observation.frame_id,
        "position_w": observation.position_w.tolist(),
        "yaw_deg": observation.yaw_deg,
        "prediction": {
            "kind": prediction.kind,
            "points_canvas": [list(point) for point in prediction.points_canvas],
            "turn_direction": prediction.turn_direction,
            "turn_steps": prediction.turn_steps,
            "valid": prediction.valid,
            "raw_text": prediction.raw_text,
            "parse_recovered": prediction.parse_recovered,
        },
        "memory": _memory_record(memory),
        "short_horizon_turns_deg": list(short_horizon_turns_deg),
        "turn_cycle_verifier": {
            "action": verifier_proposal.action,
            "turn_angle_override_deg": verifier_proposal.turn_angle_override_deg,
        },
        "latency_s": stats["latency_s"],
        "input_images": stats["input_images"],
        "visual_grid_tokens": stats["visual_grid_tokens"],
        "output_tokens": stats["output_tokens"],
        "executed_actions": 0,
        "execution_invalid": False,
        "controller_stats": {},
        "replan_reason": None,
        "execution_feedback": None,
    }


def _evaluation_habitat_config(cfg: dict, camera_cfg: dict, split: str):
    data_cfg = {
        "scene_root": cfg["scene_root"],
        "datasets": {
            cfg["dataset"]: {
                "annotation_dir": cfg["annotation_dir"],
                "internnav_config": cfg["internnav_config"],
            }
        },
        "actions": {
            **cfg["actions"],
            "max_episode_actions": cfg["actions"]["max_episode_actions"],
        },
    }
    habitat_cfg = build_habitat_config(
        cfg["dataset"],
        split,
        camera_cfg,
        data_cfg,
        include_horizontal_rgb=True,
    )
    with read_write(habitat_cfg):
        habitat_cfg.habitat.task.measurements["collisions"] = (
            CollisionsMeasurementConfig()
        )
    return habitat_cfg


def _depth_sensor_config(habitat_cfg):
    sensors = get_agent_config(habitat_cfg.habitat.simulator).sim_sensors
    return sensors.depth_sensor


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _reference_turn_stats(path: np.ndarray) -> tuple[float, int]:
    delta = np.diff(path[:, [0, 2]], axis=0)
    headings = np.rad2deg(np.arctan2(delta[:, 0], delta[:, 1]))
    turns = np.array(
        [
            (current - previous + 180.0) % 360.0 - 180.0
            for previous, current in zip(headings[:-1], headings[1:])
        ]
    )
    return float(np.abs(turns).sum()), int(np.count_nonzero(np.abs(turns) >= 7.5))


def run_split(
    cfg: dict,
    camera_cfg: dict,
    split: str,
    model,
    processor,
    rank: int,
    world_size: int,
) -> Path:
    from .policy import QwenTrajectoryPolicy

    output_dir = Path(cfg["output_dir"]) / split
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir = output_dir / "trajectories"
    if cfg.get("save_trajectories"):
        trajectory_dir.mkdir(exist_ok=True)
    subset = None
    if cfg.get("episode_subset"):
        subset = json.loads(
            Path(cfg["episode_subset"]).read_text(encoding="utf-8")
        )["splits"][split]
    ndtw_ground_truth = load_ndtw_ground_truth(cfg, split)

    habitat_cfg = _evaluation_habitat_config(cfg, camera_cfg, split)
    env = Env(habitat_cfg)
    adapter = HabitatAdapter(env)
    depth_cfg = _depth_sensor_config(habitat_cfg)
    policy = QwenTrajectoryPolicy(
        model,
        processor,
        camera_cfg,
        cfg["memory"],
        cfg["generation"],
    )
    layout = CanvasLayout.from_config(camera_cfg["canvas"])
    K = camera_intrinsics(
        camera_cfg["camera"]["width"],
        camera_cfg["camera"]["height"],
        camera_cfg["camera"]["hfov_deg"],
    )
    rank_path = output_dir / f"episodes.rank{rank:03d}.jsonl"
    if cfg.get("resume"):
        all_episodes = shard_episodes(
            env.episodes,
            0,
            1,
            cfg.get("max_episodes_per_split"),
            subset,
        )
        episodes, completed_count, pending_count = _resume_episodes(
            all_episodes,
            output_dir,
            rank,
            world_size,
        )
        file_mode = "a"
        print(
            f"[rank {rank}] {split} resume completed={completed_count} "
            f"pending={pending_count} assigned={len(episodes)}",
            flush=True,
        )
    else:
        episodes = shard_episodes(
            env.episodes,
            rank,
            world_size,
            cfg.get("max_episodes_per_split"),
            subset,
        )
        file_mode = "w"
    if cfg.get("resume") and world_size > 1:
        dist.barrier()
    with rank_path.open(file_mode, encoding="utf-8") as rank_file:
        for episode_index, episode in enumerate(episodes, start=1):
            env.current_episode = episode
            raw_observation = env.reset()
            observation = observation_from_habitat(
                raw_observation,
                env.sim,
                0,
                depth_cfg.min_depth,
                depth_cfg.max_depth,
            )
            current_horizontal_rgb = Image.fromarray(
                np.asarray(raw_observation["horizontal_rgb"], dtype=np.uint8)
            )
            memory = _build_memory(camera_cfg)
            memory.reset(observation)
            turn_trace_cfg = cfg.get("short_horizon_turn_trace", {})
            turn_trace = ShortHorizonTurnTrace(
                max_turns=turn_trace_cfg.get("max_turns", 6),
                translation_reset_m=turn_trace_cfg.get(
                    "translation_reset_m", 0.05
                ),
            )
            verifier_cfg = cfg.get("turn_cycle_verifier", {})
            verifier = None
            if verifier_cfg.get("enabled", False):
                verifier = TurnCycleVerifier(
                    window=verifier_cfg["window"],
                    max_translation_m=verifier_cfg["max_translation_m"],
                    max_net_yaw_deg=verifier_cfg["max_net_yaw_deg"],
                    recovery_turn_deg=verifier_cfg["recovery_turn_deg"],
                    max_recoveries=verifier_cfg["max_recoveries"],
                )
            executed_path = [observation.position_w.copy()]
            diagnostics = []
            decision_records = []
            execution_records = []
            action_count = 0
            stopped = False
            invalid = False
            failure = None
            execution_feedback = None
            replan_attempted = False
            instruction = episode.instruction.instruction_text
            scene_id = Path(episode.scene_id).parent.name
            episode_id = str(episode.episode_id)
            audit = None
            if cfg.get("capture_rollouts"):
                audit = PolicyRolloutAudit(
                    Path(cfg["audit_output_dir"]),
                    split,
                    scene_id,
                    episode_id,
                    instruction,
                    camera_cfg,
                    cfg["memory"],
                    depth_cfg.max_depth,
                )
                audit.save_frame(observation, "RESET", False)

            while action_count < cfg["actions"]["max_episode_actions"]:
                snapshot = memory.snapshot()
                prediction, policy_stats = policy.predict(
                    instruction,
                    snapshot,
                    current_horizontal_rgb,
                    Image.fromarray(observation.rgb),
                    turn_trace.turns_deg,
                    execution_feedback,
                )
                policy_stats["execution_feedback"] = execution_feedback
                call_id = len(diagnostics)
                diagnostics.append(policy_stats)
                verifier_proposal = TurnCycleProposal("pass")
                if verifier is not None and prediction.valid and prediction.kind == "turn":
                    candidate_turn_deg = prediction_turn_angle(
                        prediction, cfg["actions"]["turn_angle_deg"]
                    )
                    verifier_proposal = verifier.propose(candidate_turn_deg)
                decision = _decision_record(
                    call_id,
                    observation,
                    snapshot,
                    prediction,
                    policy_stats,
                    turn_trace.turns_deg,
                    verifier_proposal,
                )
                decision["execution_feedback"] = execution_feedback
                decision_records.append(decision)
                if audit is not None:
                    audit.save_decision(
                        call_id,
                        observation,
                        current_horizontal_rgb,
                        snapshot,
                        prediction,
                        policy_stats,
                        turn_trace.turns_deg,
                        verifier_proposal,
                    )
                if not prediction.valid:
                    decision["replan_reason"] = "parse"
                    if audit is not None:
                        audit.decisions[-1]["replan_reason"] = "parse"
                    if not replan_attempted:
                        execution_feedback = REPLAN_FEEDBACK["parse"]
                        replan_attempted = True
                        continue
                    invalid = True
                    failure = "parse"
                    break

                action_observations = []
                action_horizontal_rgbs = []

                def observation_builder(raw, frame_id):
                    built = observation_from_habitat(
                        raw,
                        env.sim,
                        frame_id,
                        depth_cfg.min_depth,
                        depth_cfg.max_depth,
                    )
                    action_observations.append(built)
                    action_horizontal_rgbs.append(
                        np.asarray(raw["horizontal_rgb"], dtype=np.uint8)
                    )
                    return built

                executed_prediction = prediction
                if verifier_proposal.action == "stop":
                    executed_prediction = TrajectoryPrediction(
                        kind="stop",
                        points_canvas=[],
                        raw_text="TURN_CYCLE_SAFETY_STOP",
                        valid=True,
                    )
                    failure = "turn cycle safety stop"
                result = execute_prediction(
                    executed_prediction,
                    observation,
                    adapter,
                    memory,
                    observation_builder,
                    K,
                    layout,
                    cfg["actions"],
                    call_id,
                    cfg["actions"]["max_episode_actions"] - action_count,
                    verifier_proposal.turn_angle_override_deg,
                )
                if action_horizontal_rgbs:
                    current_horizontal_rgb = Image.fromarray(action_horizontal_rgbs[-1])
                decision["executed_actions"] = len(result.records)
                decision["executed_prediction_kind"] = executed_prediction.kind
                decision["execution_invalid"] = result.invalid
                decision["controller_stats"] = result.controller_stats
                decision["replan_reason"] = result.replan_reason
                execution_records.extend(
                    _execution_record(record) for record in result.records
                )
                turn_trace.update(result.records)
                if audit is not None:
                    audit.decisions[-1]["controller_stats"] = result.controller_stats
                    audit.decisions[-1]["replan_reason"] = result.replan_reason
                    for record, action_observation in zip(
                        result.records,
                        action_observations,
                    ):
                        audit.save_frame(
                            action_observation,
                            int(record.action),
                            record.collision,
                        )
                if result.replan_reason is not None:
                    if not replan_attempted:
                        execution_feedback = REPLAN_FEEDBACK[result.replan_reason]
                        replan_attempted = True
                        continue
                    invalid = True
                    failure = result.replan_reason
                    break
                if result.invalid:
                    invalid = True
                    failure = "execution invalid"
                    break
                if verifier is not None:
                    verifier.observe(executed_prediction.kind, result.records)
                execution_feedback = None
                replan_attempted = False
                action_count += len(result.records)
                executed_path.extend(
                    record.position_after_w.copy() for record in result.records
                )
                observation = result.final_observation
                if result.stopped:
                    stopped = True
                    break
                if env.episode_over:
                    break

            executed_path_array = np.asarray(executed_path)
            reference_path = np.asarray(episode.reference_path)
            ndtw_reference_path = np.asarray(
                ndtw_ground_truth[episode_id]["locations"]
            )
            geodesic_goal_distances = np.asarray(
                [
                    env.sim.geodesic_distance(
                        position,
                        [goal.position for goal in episode.goals],
                        episode,
                    )
                    for position in executed_path
                ]
            )
            metrics = compute_episode_metrics(
                ndtw_reference_path,
                executed_path_array,
                geodesic_goal_distances,
                cfg["actions"]["success_distance_m"],
                stopped=stopped,
            )
            failure = classify_episode_failure(
                failure,
                invalid,
                stopped,
                metrics["sr"],
                action_count,
                cfg["actions"]["max_episode_actions"],
            )
            cumulative_turn_deg, turn_count = _reference_turn_stats(reference_path)
            commit_events = {
                (
                    segment["anchor_frame_id"],
                    segment["commit_reason"],
                )
                for decision in decision_records
                for segment in decision["memory"]["segments"]
                if segment["committed"]
            }
            prediction_counts = {
                kind: sum(
                    decision["prediction"]["kind"] == kind
                    for decision in decision_records
                )
                for kind in ("trajectory", "turn", "stop")
            }
            verifier_diagnostics = (
                verifier.diagnostics()
                if verifier is not None
                else {"triggers": 0, "recoveries": 0, "safety_stops": 0}
            )
            trajectory_path = trajectory_dir / f"{episode_id}.json"
            if cfg.get("save_trajectories"):
                trajectory = {
                    "method": cfg["run_name"],
                    "dataset": cfg["dataset"],
                    "split": split,
                    "scene_id": scene_id,
                    "episode_id": episode_id,
                    "instruction": instruction,
                    "reference_path_w": reference_path.tolist(),
                    "executed_path_w": executed_path_array.tolist(),
                    "geodesic_goal_distances_m": geodesic_goal_distances.tolist(),
                    "metrics": metrics,
                    "stopped": stopped,
                    "invalid": invalid,
                    "failure_class": failure,
                    "turn_cycle_verifier": verifier_diagnostics,
                    "decisions": decision_records,
                    "executions": execution_records,
                }
                trajectory_path.write_text(
                    json.dumps(trajectory, ensure_ascii=False),
                    encoding="utf-8",
                )
            if audit is not None:
                audit.finalize(reference_path, executed_path_array, metrics)

            row = {
                "method": cfg["run_name"],
                "dataset": cfg["dataset"],
                "split": split,
                "scene_id": scene_id,
                "episode_id": episode_id,
                **metrics,
                "stopped": stopped,
                "invalid": invalid,
                "failure_class": failure,
                "actions": action_count,
                "model_calls": len(diagnostics),
                "collisions": sum(record["collision"] for record in execution_records),
                "tmv_commits": len(commit_events),
                "turn_cycle_triggers": verifier_diagnostics["triggers"],
                "turn_cycle_recoveries": verifier_diagnostics["recoveries"],
                "turn_cycle_safety_stops": verifier_diagnostics["safety_stops"],
                "trajectory_predictions": prediction_counts["trajectory"],
                "turn_predictions": prediction_counts["turn"],
                "stop_predictions": prediction_counts["stop"],
                "controller_replans": sum(
                    decision["replan_reason"] is not None
                    for decision in decision_records
                ),
                "controller_replan_recoveries": sum(
                    decision["execution_feedback"] is not None
                    and decision["replan_reason"] is None
                    for decision in decision_records
                ),
                "parse_recoveries": sum(
                    decision["prediction"]["parse_recovered"]
                    for decision in decision_records
                ),
                "first_waypoint_skips": sum(
                    bool(
                        decision["controller_stats"].get(
                            "first_waypoint_skipped", False
                        )
                    )
                    for decision in decision_records
                ),
                "depth_recovered_points": sum(
                    decision["controller_stats"].get("depth_recovered_points", 0)
                    for decision in decision_records
                ),
                "depth_skipped_points": sum(
                    len(decision["controller_stats"].get("depth_skipped_indices", []))
                    for decision in decision_records
                ),
                "waypoint_rejections": sum(
                    len(decision["controller_stats"].get("waypoint_rejections", []))
                    for decision in decision_records
                ),
                "mean_latency_s": float(
                    np.mean([item["latency_s"] for item in diagnostics])
                ),
                "mean_input_images": float(
                    np.mean([item["input_images"] for item in diagnostics])
                ),
                "mean_memory_points": float(
                    np.mean(
                        [item["memory"]["points"] for item in decision_records]
                    )
                ),
                "outputs": [item["raw_text"] for item in diagnostics],
                "reference_length_m": path_length(reference_path),
                "cumulative_turn_deg": cumulative_turn_deg,
                "turn_count": turn_count,
                "instruction_tokens": len(
                    processor.tokenizer.encode(
                        instruction,
                        add_special_tokens=False,
                    )
                ),
                "trajectory_file": (
                    str(trajectory_path.relative_to(output_dir))
                    if cfg.get("save_trajectories")
                    else None
                ),
            }
            rank_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            rank_file.flush()
            print(
                f"[rank {rank}] {split} {episode_index}/{len(episodes)} "
                f"scene={scene_id} episode={episode_id} "
                f"sr={metrics['sr']:.0f} actions={action_count} "
                f"failure={failure}",
                flush=True,
            )
    env.close()
    return rank_path


def _merge_split(cfg: dict, split: str, world_size: int) -> None:
    output_dir = Path(cfg["output_dir"]) / split
    rows = []
    for rank in range(world_size):
        path = output_dir / f"episodes.rank{rank:03d}.jsonl"
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        )
    episode_keys = {
        (row["scene_id"], str(row["episode_id"])) for row in rows
    }
    assert len(episode_keys) == len(rows)
    if cfg.get("episode_subset"):
        expected = json.loads(
            Path(cfg["episode_subset"]).read_text(encoding="utf-8")
        )["splits"][split]
        assert len(rows) == len(expected)
    for row in rows:
        row["geodesic_valid"] = bool(
            row.get("geodesic_valid", np.isfinite(row["ne"]))
        )
        if not row["geodesic_valid"]:
            row["spl"] = 0.0
    _write_jsonl(output_dir / "episodes.jsonl", rows)
    failure_classes = sorted({row["failure_class"] for row in rows})
    summary = {
        "episodes": len(rows),
        **summarize_episode_metrics(rows),
        "invalid_rate": float(np.mean([row["invalid"] for row in rows])),
        "stopped_rate": float(np.mean([row["stopped"] for row in rows])),
        "failure_counts": {
            name: sum(row["failure_class"] == name for row in rows)
            for name in failure_classes
        },
        "controller_recovery": {
            name: int(sum(row.get(name, 0) for row in rows))
            for name in (
                "controller_replans",
                "controller_replan_recoveries",
                "parse_recoveries",
                "first_waypoint_skips",
            )
        },
        "turn_cycle": {
            "triggers": int(sum(row.get("turn_cycle_triggers", 0) for row in rows)),
            "recoveries": int(
                sum(row.get("turn_cycle_recoveries", 0) for row in rows)
            ),
            "safety_stops": int(
                sum(row.get("turn_cycle_safety_stops", 0) for row in rows)
            ),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    runtime = {
        "decision_latency_ms": float(
            1000.0 * np.mean([row["mean_latency_s"] for row in rows])
        ),
        "peak_memory_gb": float(torch.cuda.max_memory_allocated() / 1024**3),
        "mean_visual_inputs": float(
            np.mean([row["mean_input_images"] for row in rows])
        ),
        "vlm_calls": int(sum(row["model_calls"] for row in rows)),
        "env_actions": int(sum(row["actions"] for row in rows)),
    }
    (output_dir / "runtime.json").write_text(
        json.dumps(runtime, indent=2),
        encoding="utf-8",
    )


def evaluate(config_path: str | Path) -> None:
    cfg = load_config(config_path)
    camera_cfg = load_config(cfg["camera_config"])
    rank, world_size, local_rank = _rank_context()
    from .modeling import load_qwen3_vl_checkpoint

    device = torch.device(f"cuda:{local_rank}")
    model, processor = load_qwen3_vl_checkpoint(cfg["checkpoint"], device)
    if rank == 0:
        save_run_config(cfg, cfg["output_dir"])
    for split in cfg["splits"]:
        run_split(cfg, camera_cfg, split, model, processor, rank, world_size)
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            _merge_split(cfg, split, world_size)
        if world_size > 1:
            dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()
