from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .canvas import (
    CanvasLayout,
    compose_navigation_canvas,
    draw_execution_trajectory,
)
from .memory import render_segment
from .records import MemoryTrace, Observation, TrajectoryPrediction
from .turn_state import TurnCycleProposal


def _contact_sheet(
    items: list[tuple[str, Path]],
    output_path: Path,
    columns: int = 4,
) -> None:
    tile_width, tile_height, label_height = 320, 240, 24
    rows = (len(items) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * tile_width, rows * (tile_height + label_height)),
        "black",
    )
    draw = ImageDraw.Draw(sheet)
    for index, (label, path) in enumerate(items):
        x = index % columns * tile_width
        y = index // columns * (tile_height + label_height)
        image = Image.open(path).convert("RGB").resize((tile_width, tile_height))
        sheet.paste(image, (x, y + label_height))
        draw.text((x + 4, y + 4), label, fill="white")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def _contact_sheet_pages(
    items: list[tuple[str, Path]],
    output_dir: Path,
    stem: str,
    page_size: int = 16,
) -> None:
    for page, start in enumerate(range(0, len(items), page_size)):
        _contact_sheet(
            items[start : start + page_size],
            output_dir / f"{stem}_{page:03d}.jpg",
        )


def _rgbd_image(
    observation: Observation,
    label: str,
    max_depth_m: float,
) -> Image.Image:
    rgb = Image.fromarray(observation.rgb)
    depth_u8 = np.rint(
        np.clip(observation.depth_m / max_depth_m, 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    depth = ImageOps.colorize(
        Image.fromarray(depth_u8),
        black=(68, 1, 84),
        white=(253, 231, 37),
    )
    review = Image.new("RGB", (rgb.width + depth.width, rgb.height + 24), "black")
    review.paste(rgb, (0, 24))
    review.paste(depth, (rgb.width, 24))
    draw = ImageDraw.Draw(review)
    draw.text((4, 5), f"{label} | RGB", fill="white")
    draw.text((rgb.width + 4, 5), f"Depth 0-{max_depth_m:g} m", fill="white")
    return review


def _text_tile(text: str, path: Path, size: tuple[int, int]) -> Path:
    image = Image.new("RGB", size, "black")
    ImageDraw.Draw(image).text((24, size[1] // 2), text, fill="white")
    image.save(path, quality=92)
    return path


def _topdown_path(
    reference_path: np.ndarray,
    executed_path: np.ndarray,
    output_path: Path,
) -> None:
    size, margin = 900, 60
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    points = np.concatenate([reference_path[:, [0, 2]], executed_path[:, [0, 2]]])
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    span = np.maximum(upper - lower, 1e-6)

    def project(path: np.ndarray) -> list[tuple[int, int]]:
        normalized = (path[:, [0, 2]] - lower) / span
        return [
            (
                int(margin + point[0] * (size - 2 * margin)),
                int(margin + point[1] * (size - 2 * margin)),
            )
            for point in normalized
        ]

    reference_uv = project(reference_path)
    executed_uv = project(executed_path)
    if len(reference_uv) > 1:
        draw.line(reference_uv, fill=(230, 150, 20), width=5)
    if len(executed_uv) > 1:
        draw.line(executed_uv, fill=(20, 170, 80), width=5)
    radius = 8
    for point, color in (
        (reference_uv[0], (30, 80, 220)),
        (reference_uv[-1], (220, 40, 40)),
        (executed_uv[-1], (20, 20, 20)),
    ):
        draw.ellipse(
            (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
            fill=color,
        )
    draw.text((20, 18), "Reference: orange | Executed: green", fill="black")
    image.save(output_path, quality=95)


class PolicyRolloutAudit:
    def __init__(
        self,
        root: Path,
        split: str,
        scene_id: str,
        episode_id: str,
        instruction: str,
        camera_cfg: dict,
        memory_cfg: dict,
        max_depth_m: float,
    ) -> None:
        self.episode_dir = root / split / scene_id / episode_id
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.instruction = instruction
        self.camera_cfg = camera_cfg
        self.memory_cfg = memory_cfg
        self.max_depth_m = max_depth_m
        self.layout = CanvasLayout.from_config(camera_cfg["canvas"])
        self.frames = []
        self.decisions = []
        self.frame_items: list[tuple[str, Path]] = []
        self.prediction_items: list[tuple[str, Path]] = []
        self.memory_items: list[tuple[str, Path]] = []

    def save_frame(
        self,
        observation: Observation,
        action: int | str,
        collision: bool,
    ) -> None:
        frame_dir = self.episode_dir / "frames"
        rgbd_dir = self.episode_dir / "rgbd"
        frame_dir.mkdir(exist_ok=True)
        rgbd_dir.mkdir(exist_ok=True)
        stem = f"{observation.frame_id:05d}"
        rgb_path = frame_dir / f"{stem}.jpg"
        depth_path = frame_dir / f"{stem}.depth.png"
        rgbd_path = rgbd_dir / f"{stem}.jpg"
        Image.fromarray(observation.rgb).save(rgb_path, quality=90)
        depth_mm = np.rint(observation.depth_m * 1000.0).astype(np.uint16)
        Image.fromarray(depth_mm).save(depth_path)
        label = (
            f"frame={stem} action={action} yaw={observation.yaw_deg:.1f} "
            f"collision={int(collision)}"
        )
        _rgbd_image(observation, label, self.max_depth_m).save(rgbd_path, quality=92)
        self.frame_items.append((label, rgbd_path))
        self.frames.append(
            {
                "frame_id": observation.frame_id,
                "action_from_previous": action,
                "collision": collision,
                "position_w": observation.position_w.tolist(),
                "yaw_deg": observation.yaw_deg,
                "rgb": str(rgb_path.relative_to(self.episode_dir)),
                "depth": str(depth_path.relative_to(self.episode_dir)),
                "rgbd": str(rgbd_path.relative_to(self.episode_dir)),
            }
        )

    def save_decision(
        self,
        call_id: int,
        observation: Observation,
        current_horizontal_rgb: Image.Image,
        memory: MemoryTrace,
        prediction: TrajectoryPrediction,
        stats: dict,
        short_horizon_turns_deg: list[float],
        verifier_proposal: TurnCycleProposal,
    ) -> None:
        decision_dir = self.episode_dir / "decisions" / f"{call_id:05d}"
        memory_dir = decision_dir / "memory"
        memory_dir.mkdir(parents=True, exist_ok=True)
        canvas = compose_navigation_canvas(
            Image.fromarray(observation.rgb),
            self.layout,
            self.camera_cfg["style"],
        )
        canvas_path = decision_dir / "current_canvas.jpg"
        canvas.save(canvas_path, quality=92)
        horizontal_path = decision_dir / "current_horizontal_rgb.jpg"
        current_horizontal_rgb.save(horizontal_path, quality=92)
        prediction_path = decision_dir / "prediction.jpg"
        draw_execution_trajectory(
            canvas.copy(),
            prediction.points_canvas,
            self.camera_cfg["style"],
        ).save(prediction_path, quality=92)

        memory_items = []
        segment_records = []
        for index, segment in enumerate(memory.segments):
            if segment.anchor_frame_id == 0:
                memory_items.append(
                    (
                        "TEXT: Start observation:",
                        _text_tile(
                            "Start observation:",
                            memory_dir / f"{index:02d}_start.jpg",
                            (640, 480),
                        ),
                    )
                )
            image_path = memory_dir / f"{index:02d}_anchor.jpg"
            render_segment(
                segment,
                self.memory_cfg["mode"],
                self.camera_cfg["style"],
            ).save(image_path, quality=92)
            memory_items.append(
                (
                    f"anchor={segment.anchor_frame_id} points={len(segment.points_uv)}",
                    image_path,
                )
            )
            if self.memory_cfg["include_transition"] and segment.transition_after:
                memory_items.append(
                    (
                        f"TEXT: {segment.transition_after}",
                        _text_tile(
                            segment.transition_after,
                            memory_dir / f"{index:02d}_transition.jpg",
                            (640, 480),
                        ),
                    )
                )
            segment_records.append(
                {
                    "anchor_frame_id": segment.anchor_frame_id,
                    "points_uv": [list(point) for point in segment.points_uv],
                    "committed": segment.committed,
                    "commit_reason": segment.commit_reason,
                    "transition_after": segment.transition_after,
                    "image": str(image_path.relative_to(self.episode_dir)),
                }
            )
        overview_path = decision_dir / "memory_overview.jpg"
        if memory_items:
            _contact_sheet(memory_items, overview_path)
        else:
            _text_tile("GETM empty", overview_path, (640, 480))

        label = (
            f"call={call_id} frame={observation.frame_id} kind={prediction.kind} "
            f"points={len(prediction.points_canvas)}"
        )
        self.prediction_items.append((label, prediction_path))
        self.memory_items.append((label, overview_path))
        self.decisions.append(
            {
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
                    "image": str(prediction_path.relative_to(self.episode_dir)),
                },
                "stats": stats,
                "short_horizon_turns_deg": list(short_horizon_turns_deg),
                "turn_cycle_verifier": {
                    "action": verifier_proposal.action,
                    "turn_angle_override_deg": (
                        verifier_proposal.turn_angle_override_deg
                    ),
                },
                "current_canvas": str(canvas_path.relative_to(self.episode_dir)),
                "current_horizontal_rgb": str(horizontal_path.relative_to(self.episode_dir)),
                "memory": segment_records,
                "memory_overview": str(overview_path.relative_to(self.episode_dir)),
            }
        )

    def finalize(
        self,
        reference_path: np.ndarray,
        executed_path: np.ndarray,
        metrics: dict,
    ) -> None:
        contact_dir = self.episode_dir / "contact_sheets"
        _contact_sheet_pages(self.frame_items, contact_dir, "rgbd")
        _contact_sheet_pages(self.prediction_items, contact_dir, "predictions")
        _contact_sheet_pages(self.memory_items, contact_dir, "memory")
        topdown_path = self.episode_dir / "topdown_path.jpg"
        _topdown_path(reference_path, executed_path, topdown_path)
        timeline = {
            "instruction": self.instruction,
            "camera": self.camera_cfg["camera"],
            "memory_config": self.memory_cfg,
            "metrics": metrics,
            "reference_path_w": reference_path.tolist(),
            "executed_path_w": executed_path.tolist(),
            "topdown_path": topdown_path.name,
            "frames": self.frames,
            "decisions": self.decisions,
        }
        (self.episode_dir / "timeline.json").write_text(
            json.dumps(timeline, indent=2),
            encoding="utf-8",
        )
