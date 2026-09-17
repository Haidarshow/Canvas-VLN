from __future__ import annotations

import time

import torch
from PIL import Image

from .canvas import CanvasLayout, compose_navigation_canvas, parse_prediction
from .prompts import build_user_content, system_prompt
from .memory import render_segment
from .records import MemoryTrace, TrajectoryPrediction


def build_policy_messages(
    instruction: str,
    memory: MemoryTrace,
    current_horizontal_rgb: Image.Image,
    current_rgb: Image.Image,
    camera_cfg: dict,
    memory_cfg: dict,
    short_horizon_turns_deg: list[float] | None = None,
    execution_feedback: str | None = None,
) -> tuple[list[dict], list[Image.Image]]:
    layout = CanvasLayout.from_config(camera_cfg["canvas"])
    history = [
        (
            render_segment(segment, memory_cfg["mode"], camera_cfg["style"]),
            segment.transition_after,
            segment.anchor_frame_id == 0,
        )
        for segment in memory.segments
    ]
    current_canvas = compose_navigation_canvas(
        current_rgb,
        layout,
        camera_cfg["style"],
    )
    user_content = build_user_content(
        instruction,
        history,
        current_canvas,
        (
            current_horizontal_rgb
            if memory_cfg.get("include_horizontal_rgb", True)
            else None
        ),
        memory_cfg["include_transition"] and memory_cfg["mode"] == "getm",
        memory_cfg.get("prompt_style", "legacy"),
        short_horizon_turns_deg,
        execution_feedback,
    )
    messages = [
        {
            "role": "system",
            "content": system_prompt(
                memory_cfg.get("prompt_style", "legacy"),
                memory_cfg.get("include_horizontal_rgb", True),
                memory_cfg["mode"],
            ),
        },
        {"role": "user", "content": user_content},
    ]
    images = [item["image"] for item in user_content if item["type"] == "image"]
    return messages, images


class QwenTrajectoryPolicy:
    def __init__(
        self,
        model,
        processor,
        camera_cfg: dict,
        memory_cfg: dict,
        generation_cfg: dict,
    ) -> None:
        self.model = model
        self.processor = processor
        self.camera_cfg = camera_cfg
        self.memory_cfg = memory_cfg
        self.generation_cfg = generation_cfg
        self.layout = CanvasLayout.from_config(camera_cfg["canvas"])

    def predict(
        self,
        instruction: str,
        memory: MemoryTrace,
        current_horizontal_rgb: Image.Image,
        current_rgb: Image.Image,
        short_horizon_turns_deg: list[float] | None = None,
        execution_feedback: str | None = None,
    ) -> tuple[TrajectoryPrediction, dict]:
        messages, images = build_policy_messages(
            instruction,
            memory,
            current_horizontal_rgb,
            current_rgb,
            self.camera_cfg,
            self.memory_cfg,
            short_horizon_turns_deg,
            execution_feedback,
        )
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt",
        ).to(self.model.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=self.generation_cfg["do_sample"],
                num_beams=self.generation_cfg["num_beams"],
                max_new_tokens=self.generation_cfg["max_new_tokens"],
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - start
        generated = output[0, inputs["input_ids"].shape[1] :]
        raw_text = self.processor.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )
        prediction = parse_prediction(raw_text, self.layout)
        diagnostics = {
            "latency_s": latency,
            "input_images": len(images),
            "visual_grid_tokens": int(inputs["image_grid_thw"].prod(dim=1).sum()),
            "output_tokens": int(len(generated)),
            "raw_text": raw_text,
        }
        return prediction, diagnostics
