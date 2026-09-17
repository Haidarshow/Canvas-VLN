from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from .records import TrajectoryPrediction


@dataclass(frozen=True)
class CanvasLayout:
    width: int
    height: int
    rgb_x: int
    rgb_y: int
    rgb_width: int
    rgb_height: int
    max_turn_deg: float

    @classmethod
    def from_config(cls, cfg: dict) -> "CanvasLayout":
        return cls(**cfg)


def compose_navigation_canvas(
    rgb: Image.Image,
    layout: CanvasLayout,
    style: dict,
) -> Image.Image:
    canvas = Image.new(
        "RGB", (layout.width, layout.height), tuple(style["background_color"])
    )
    canvas.paste(rgb, (layout.rgb_x, layout.rgb_y))
    return canvas


def draw_execution_trajectory(
    rgb: Image.Image,
    points_uv: Sequence[tuple[int, int]],
    style: dict,
) -> Image.Image:
    image = rgb.copy()
    draw = ImageDraw.Draw(image)
    color = tuple(style["trajectory_color"])
    if len(points_uv) > 1:
        draw.line(points_uv, fill=color, width=style["trajectory_line_width"])
    radius = style["trajectory_point_radius"]
    for index, (u, v) in enumerate(points_uv, start=1):
        draw.ellipse([u - radius, v - radius, u + radius, v + radius], fill=color)
        draw.text((u + radius + 1, v - radius), str(index), fill="white")
    return image


def rgb_to_canvas(points_uv: np.ndarray, layout: CanvasLayout) -> np.ndarray:
    return np.asarray(points_uv) + np.array([layout.rgb_x, layout.rgb_y])


def canvas_to_rgb(points_canvas: np.ndarray, layout: CanvasLayout) -> np.ndarray:
    return np.asarray(points_canvas) - np.array([layout.rgb_x, layout.rgb_y])


def _is_trajectory_point(point: tuple[int, int], layout: CanvasLayout) -> bool:
    u, v = point
    return (
        layout.rgb_x <= u < layout.rgb_x + layout.rgb_width
        and layout.rgb_y <= v < layout.rgb_y + layout.rgb_height
    )


def serialize_points(points: Sequence[tuple[int, int]]) -> str:
    return "[" + ",".join(f"({u},{v})" for u, v in points) + "]"


def serialize_turn(direction: str, steps: int) -> str:
    return f"TURN_{direction.upper()} {steps}"


def parse_prediction(text: str, layout: CanvasLayout) -> TrajectoryPrediction:
    output = text.strip()
    if output == "STOP":
        return TrajectoryPrediction("stop", [], text, True)
    turn = re.fullmatch(r"TURN_(LEFT|RIGHT) ([1-9]\d*)", output)
    if turn is not None:
        steps = int(turn.group(2))
        valid = steps * 15 <= layout.max_turn_deg
        return TrajectoryPrediction(
            "turn" if valid else None,
            [],
            text,
            valid,
            turn.group(1).lower() if valid else None,
            steps if valid else 0,
        )
    coordinate_list = re.fullmatch(
        r"\[\s*\(-?\d+\s*,\s*-?\d+\)"
        r"(?:\s*,\s*\(-?\d+\s*,\s*-?\d+\))*\s*\]",
        output,
    )
    pair_pattern = r"\((-?\d+)\s*,\s*(-?\d+)\)"
    extracted = [
        (int(u), int(v)) for u, v in re.findall(pair_pattern, output)
    ]
    if coordinate_list is not None:
        points = extracted[:8]
        if all(_is_trajectory_point(point, layout) for point in points):
            return TrajectoryPrediction("trajectory", points, text, True)
    if not (output.startswith("[") and output.endswith("]")):
        return TrajectoryPrediction(None, [], text, False)
    points = [
        point for point in extracted if _is_trajectory_point(point, layout)
    ][:8]
    if not points:
        return TrajectoryPrediction(None, [], text, False)
    return TrajectoryPrediction(
        "trajectory", points, text, True, parse_recovered=True
    )
