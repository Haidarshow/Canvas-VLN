from __future__ import annotations

from PIL import Image

from .turn_state import format_short_horizon_turns


SYSTEM_PROMPT = (
    "You are a visual navigation policy. Follow the instruction using execution "
    "history, the current horizontal RGB view, and the current trajectory canvas."
)
CONCISE_ROLE_SYSTEM_PROMPT = (
    "You are a visual navigation policy. Follow the instruction using past executed "
    "trajectory memory, recent turns if provided, and the current horizontal RGB "
    "and trajectory canvas. Predict the next action."
)
CONCISE_ROLE_RAW_SYSTEM_PROMPT = (
    "You are a visual navigation policy. Follow the instruction using past executed "
    "visual memory, recent turns if provided, and the current horizontal RGB and "
    "trajectory canvas. Predict the next action."
)
CONCISE_ROLE_SYSTEM_PROMPT_NO_HORIZONTAL = (
    "You are a visual navigation policy. Follow the instruction using past executed "
    "trajectory memory, recent turns if provided, and the current trajectory canvas. "
    "Predict the next action."
)
ROLE_SEPARATED_SYSTEM_PROMPT = (
    "You are a visual navigation policy. Historical images show past observations "
    "and already executed motion. The last two images are the current horizontal RGB "
    "view and trajectory canvas. Predict the next action for the trajectory canvas."
)
OUTPUT_CONSTRAINT_NO_HORIZONTAL = (
    "Return exactly one of: [(u1,v1),(u2,v2),...] for a forward trajectory on the "
    "current trajectory canvas; TURN_LEFT n or TURN_RIGHT n for n consecutive "
    "15-degree rotations; STOP."
)
OUTPUT_CONSTRAINT = (
    f"{OUTPUT_CONSTRAINT_NO_HORIZONTAL} Never predict coordinates on the horizontal "
    "RGB view."
)


def system_prompt(
    prompt_style: str,
    include_horizontal_rgb: bool = True,
    memory_mode: str = "getm",
) -> str:
    if not include_horizontal_rgb:
        if prompt_style == "role_separated":
            return (
                "You are a visual navigation policy. Historical images show past "
                "observations and already executed motion. The last image is the "
                "current trajectory canvas. Predict its next action."
            )
        if prompt_style == "concise_role_shtt":
            return CONCISE_ROLE_SYSTEM_PROMPT_NO_HORIZONTAL
        return (
            "You are a visual navigation policy. Follow the instruction using "
            "execution history and the current trajectory canvas."
        )
    if prompt_style == "role_separated":
        return ROLE_SEPARATED_SYSTEM_PROMPT
    if prompt_style == "concise_role_shtt":
        if memory_mode == "raw":
            return CONCISE_ROLE_RAW_SYSTEM_PROMPT
        return CONCISE_ROLE_SYSTEM_PROMPT
    return SYSTEM_PROMPT


def _transition_sentence(text: str) -> str:
    return f"Then the camera {text[0].lower() + text[1:]}."


def _past_transition_sentence(text: str, segment_index: int) -> str:
    return (
        f"Past camera rotation after historical segment {segment_index}: "
        f"{text[0].lower() + text[1:]}."
    )


def build_user_content(
    instruction: str,
    history: list[tuple[Image.Image, str | None, bool]],
    current_canvas: Image.Image,
    current_horizontal_rgb: Image.Image | None,
    include_transition: bool,
    prompt_style: str = "legacy",
    short_horizon_turns_deg: list[float] | None = None,
    execution_feedback: str | None = None,
) -> list[dict]:
    content: list[dict] = [
        {"type": "text", "text": f"Navigation instruction: {instruction}"}
    ]
    for segment_index, (image, transition_after, is_start) in enumerate(
        history, start=1
    ):
        if prompt_style == "concise_role_shtt":
            label = (
                "Past start observation:"
                if is_start
                else f"Past executed memory segment {segment_index}:"
            )
            content.append({"type": "text", "text": label})
        elif prompt_style == "role_separated":
            if is_start:
                label = (
                    "Historical start observation (past context; do not treat it "
                    "as the current view):"
                )
            else:
                label = (
                    f"Historical executed trajectory segment {segment_index} "
                    "(past context; green points show motion already executed; "
                    "do not execute them again):"
                )
            content.append({"type": "text", "text": label})
        elif is_start:
            content.append({"type": "text", "text": "Start observation:"})
        content.append({"type": "image", "image": image})
        if include_transition and transition_after is not None:
            transition = (
                (
                    f"Past yaw transition after segment {segment_index}: "
                    f"{transition_after[0].lower() + transition_after[1:]}."
                )
                if prompt_style == "concise_role_shtt"
                else (
                    _past_transition_sentence(transition_after, segment_index)
                    if prompt_style == "role_separated"
                    else _transition_sentence(transition_after)
                )
            )
            content.append({"type": "text", "text": transition})
    if prompt_style == "concise_role_shtt":
        turn_trace = format_short_horizon_turns(short_horizon_turns_deg or [])
        if turn_trace is not None:
            content.append({"type": "text", "text": turn_trace})
    if current_horizontal_rgb is not None:
        content.append(
            {"type": "text", "text": "Current horizontal RGB view (semantic context):"}
        )
        content.append({"type": "image", "image": current_horizontal_rgb})
    content.append(
        {"type": "text", "text": "Current trajectory canvas (coordinate frame):"}
    )
    content.append({"type": "image", "image": current_canvas})
    if execution_feedback is not None:
        content.append(
            {"type": "text", "text": f"Execution feedback: {execution_feedback}"}
        )
    content.append(
        {
            "type": "text",
            "text": (
                OUTPUT_CONSTRAINT
                if current_horizontal_rgb is not None
                else OUTPUT_CONSTRAINT_NO_HORIZONTAL
            ),
        }
    )
    return content

