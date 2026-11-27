"""Shared helpers for Qwen2-VL LoRA training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

VLM_PIXELS = 448 * 448  # 448x448 -> 256 visual tokens after Qwen2-VL 2x2 merge
SYSTEM = "You are a remote-sensing analyst. Answer questions about Sentinel-1 SAR and Sentinel-2 optical satellite images."


def read_jsonl(path: str | Path, limit: int = 0) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def load_processor(model_name: str):
    from transformers import AutoProcessor

    # Qwen2-VL's size dict is in pixels: shortest_edge=min_pixels, longest_edge=max_pixels.
    return AutoProcessor.from_pretrained(
        model_name, size={"shortest_edge": VLM_PIXELS, "longest_edge": VLM_PIXELS})


def messages_for(question: str, answer: str | None = None) -> list[dict]:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "image"},
                                     {"type": "text", "text": question}]},
    ]
    if answer is not None:
        messages.append({"role": "assistant",
                         "content": [{"type": "text", "text": answer}]})
    return messages


def load_image(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


class TrainCollator:
    """Tokenise image+question+answer and mask everything except the answer."""

    def __init__(self, processor, max_length: int = 1024) -> None:
        self.processor = processor
        self.max_length = max_length
        tok = processor.tokenizer
        self.assistant_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def _answer_start(self, ids: list[int]) -> int:
        n = len(self.assistant_ids)
        for i in range(len(ids) - n, -1, -1):
            if ids[i:i + n] == self.assistant_ids:
                return i + n
        return len(ids)

    def __call__(self, batch: list[dict]) -> dict:
        texts = [self.processor.apply_chat_template(
            messages_for(s["question"], s["answer"]), tokenize=False) for s in batch]
        images = [load_image(s["image"]) for s in batch]
        enc = self.processor(text=texts, images=images, padding=True,
                             return_tensors="pt")
        labels = enc["input_ids"].clone()
        for row, ids in enumerate(enc["input_ids"].tolist()):
            start = self._answer_start(ids)
            labels[row, :start] = -100
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc


def load_model(model_name: str, adapter: str | None = None, train: bool = False):
    from transformers import Qwen2VLForConditionalGeneration

    # Native bf16 needs compute capability >= 8 (Ampere+). Older GPUs such as the T4
    # report is_bf16_supported() but only emulate it, which is ~10x slower than fp16.
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=dtype, attn_implementation="sdpa",
        device_map={"": 0} if torch.cuda.is_available() else None)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    return model, dtype
