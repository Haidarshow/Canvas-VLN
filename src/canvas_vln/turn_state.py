from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .geometry import signed_yaw_delta_deg
from .records import ExecutionRecord


LEFT = 2
RIGHT = 3


def short_horizon_turns(
    actions: np.ndarray,
    positions_w: np.ndarray,
    yaw_deg: np.ndarray,
    decision_step: int,
    max_turns: int = 6,
    translation_reset_m: float = 0.05,
) -> list[float]:
    turns: list[float] = []
    for index, action in enumerate(actions[:decision_step]):
        translation = float(
            np.linalg.norm(positions_w[index + 1] - positions_w[index])
        )
        if translation >= translation_reset_m:
            turns.clear()
        elif int(action) in (LEFT, RIGHT):
            turns.append(
                signed_yaw_delta_deg(yaw_deg[index], yaw_deg[index + 1])
            )
            turns = turns[-max_turns:]
    return turns


def format_short_horizon_turns(turns_deg: list[float]) -> str | None:
    if not turns_deg:
        return None
    tokens = [
        f"{'L' if angle > 0.0 else 'R'}{round(abs(angle))}"
        for angle in turns_deg
    ]
    net = sum(turns_deg)
    net_text = "0" if round(abs(net)) == 0 else (
        f"{'L' if net > 0.0 else 'R'}{round(abs(net))}"
    )
    return (
        "Recent executed turns since last translation: "
        f"{', '.join(tokens)} (net {net_text})."
    )


class ShortHorizonTurnTrace:
    def __init__(
        self,
        max_turns: int = 6,
        translation_reset_m: float = 0.05,
    ) -> None:
        self.max_turns = max_turns
        self.translation_reset_m = translation_reset_m
        self.turns_deg: list[float] = []

    def update(self, records: list[ExecutionRecord]) -> None:
        for record in records:
            if record.translation_m >= self.translation_reset_m:
                self.turns_deg.clear()
            elif record.action in (LEFT, RIGHT):
                self.turns_deg.append(record.yaw_delta_deg)
                self.turns_deg = self.turns_deg[-self.max_turns :]


@dataclass(frozen=True)
class TurnCycleProposal:
    action: Literal["pass", "recover", "stop"]
    turn_angle_override_deg: float | None = None


class TurnCycleVerifier:
    def __init__(
        self,
        window: int = 6,
        max_translation_m: float = 0.05,
        max_net_yaw_deg: float = 20.0,
        recovery_turn_deg: float = 15.0,
        max_recoveries: int = 1,
    ) -> None:
        self.window = window
        self.max_translation_m = max_translation_m
        self.max_net_yaw_deg = max_net_yaw_deg
        self.recovery_turn_deg = recovery_turn_deg
        self.max_recoveries = max_recoveries
        self._turns: list[tuple[float, float]] = []
        self.triggers = 0
        self.recoveries = 0
        self.safety_stops = 0

    def propose(self, candidate_turn_deg: float) -> TurnCycleProposal:
        window = self._turns[-(self.window - 1) :] + [(candidate_turn_deg, 0.0)]
        if len(window) < self.window:
            return TurnCycleProposal("pass")
        angles = [item[0] for item in window]
        alternating = all(
            np.sign(previous) != np.sign(current)
            for previous, current in zip(angles[:-1], angles[1:])
        )
        translation = sum(item[1] for item in window)
        if not (
            alternating
            and translation < self.max_translation_m
            and abs(sum(angles)) <= self.max_net_yaw_deg
        ):
            return TurnCycleProposal("pass")
        self.triggers += 1
        if self.recoveries < self.max_recoveries:
            self.recoveries += 1
            direction = np.sign(self._turns[-1][0])
            return TurnCycleProposal(
                "recover",
                float(direction * self.recovery_turn_deg),
            )
        self.safety_stops += 1
        return TurnCycleProposal("stop")

    def observe(self, prediction_kind: str, records: list[ExecutionRecord]) -> None:
        if prediction_kind != "turn":
            self._turns.clear()
            return
        angle = sum(record.yaw_delta_deg for record in records)
        translation = sum(record.translation_m for record in records)
        self._turns.append((angle, translation))
        self._turns = self._turns[-self.window :]

    def diagnostics(self) -> dict[str, int]:
        return {
            "triggers": self.triggers,
            "recoveries": self.recoveries,
            "safety_stops": self.safety_stops,
        }
