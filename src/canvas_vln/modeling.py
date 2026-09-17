from __future__ import annotations

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration



def load_qwen3_vl_checkpoint(checkpoint: str, device):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": device},
    )
    processor = AutoProcessor.from_pretrained(checkpoint)
    model.eval()
    model.config.use_cache = True
    return model, processor
