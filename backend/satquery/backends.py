"""Vision-language model backends."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio


class ModelBackend(ABC):
    """Interface for VQA, captioning, and grounding models."""

    name: str

    @abstractmethod
    def vqa(self, image_path: str | Path, question: str) -> dict:
        """Answer a question about an image."""

    @abstractmethod
    def caption(self, image_path: str | Path) -> dict:
        """Describe an image."""

    @abstractmethod
    def ground(self, image_path: str | Path, prompt: str) -> dict:
        """Locate a described region and return a bounding box."""


class MockBackend(ModelBackend):
    """Deterministic placeholder backend that runs entirely offline."""

    name = "MockBackend (demo mode)"

    def _profile(self, image_path: str | Path) -> tuple[str, float]:
        try:
            with rasterio.open(image_path) as dataset:
                data = dataset.read().astype("float32")
                if data.shape[0] >= 3:
                    mean = float(np.nanmean(data[:3]))
                    if mean > 200:
                        return "cloud and sparse visible ground", 0.58
                    return "rural land cover with varied surfaces", 0.61
                if np.nanmean(data) < -5:
                    return "SAR scene containing low-backscatter water areas", 0.64
        except (rasterio.errors.RasterioIOError, ValueError):
            pass
        return "a satellite scene", 0.55

    def vqa(self, image_path: str | Path, question: str) -> dict:
        profile, confidence = self._profile(image_path)
        question_lower = question.lower()
        if "flood" in question_lower or "water" in question_lower:
            answer = "Water is visible in part of this demo scene."
        elif "built" in question_lower or "urban" in question_lower:
            answer = "The scene shows some built-up areas."
        else:
            answer = f"This demo image appears to contain {profile}."
        return {
            "answer": answer,
            "confidence": confidence,
            "demo_mode": True,
            "backend": self.name,
        }

    def caption(self, image_path: str | Path) -> dict:
        profile, confidence = self._profile(image_path)
        return {
            "caption": f"Demo mode: the scene appears to show {profile}.",
            "confidence": confidence,
            "demo_mode": True,
            "backend": self.name,
        }

    def ground(self, image_path: str | Path, prompt: str) -> dict:
        try:
            with rasterio.open(image_path) as dataset:
                width, height = dataset.width, dataset.height
        except rasterio.errors.RasterioIOError:
            width, height = 64, 64
        box = [round(width * 0.2), round(height * 0.2),
               round(width * 0.5), round(height * 0.5)]
        return {
            "prompt": prompt,
            "bbox": box,
            "confidence": 0.54,
            "demo_mode": True,
            "backend": self.name,
        }


QWEN_SYSTEM = ("You are a remote-sensing analyst. Answer questions about Sentinel-1 "
               "SAR and Sentinel-2 optical satellite images.")  # = training prompt
QWEN_PIXELS = 448 * 448


class QwenVLBackend(ModelBackend):
    """Hugging Face Qwen2-VL, optionally with the BigEarthNet.txt LoRA adapter.

    Prompts, system message and image preprocessing match training/qwen/ so the
    adapter sees the same input distribution it was fine-tuned on.
    """

    def __init__(self) -> None:
        self.model_name = os.getenv("QWEN_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
        self.lora_path = os.getenv("QWEN_LORA_PATH") or None
        self.name = "Qwen2-VL + BigEarthNet.txt LoRA" if self.lora_path else "Qwen2-VL (untuned)"
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "QwenVLBackend requires the optional transformers package."
            ) from exc
        self._processor = AutoProcessor.from_pretrained(
            self.model_name,
            size={"shortest_edge": QWEN_PIXELS, "longest_edge": QWEN_PIXELS})
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_name, torch_dtype=dtype, device_map="auto"
        )
        if self.lora_path:
            from peft import PeftModel
            self._model = PeftModel.from_pretrained(self._model, self.lora_path)
        self._model.eval()

    def _generate(self, image_path: str | Path, prompt: str,
                  max_new_tokens: int = 128) -> tuple[str, float]:
        """Return (text, confidence) where confidence is the mean token probability."""
        self._load()
        import torch

        from .vlm_preprocess import render_raster

        image, _ = render_raster(image_path)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": QWEN_SYSTEM}]},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": prompt}]},
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[image], return_tensors="pt")
        inputs = inputs.to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens,
                                       do_sample=False, output_scores=True,
                                       return_dict_in_generate=True)
        new_tokens = out.sequences[0, inputs["input_ids"].shape[1]:]
        answer = self._processor.decode(new_tokens, skip_special_tokens=True).strip()
        probs = [torch.softmax(score[0].float(), -1)[tok].item()
                 for score, tok in zip(out.scores, new_tokens)]
        confidence = float(np.exp(np.mean(np.log(np.maximum(probs, 1e-9))))) if probs else 0.5
        return answer, round(confidence, 3)

    def vqa(self, image_path: str | Path, question: str) -> dict:
        q = question.strip()
        if q.lower().split(" ")[0] in {"is", "are", "does", "do", "can", "was",
                                        "were", "has", "have"}:
            q += " Answer yes or no."
        answer, confidence = self._generate(image_path, q, 32)
        return {"answer": answer, "confidence": confidence,
                "demo_mode": False, "backend": self.name}

    def caption(self, image_path: str | Path) -> dict:
        text, confidence = self._generate(
            image_path, "Describe this satellite image, including the observed land cover.",
            200)
        return {"caption": text, "confidence": confidence,
                "demo_mode": False, "backend": self.name}

    def ground(self, image_path: str | Path, prompt: str) -> dict:
        import re

        text, confidence = self._generate(
            image_path, f"Create a bounding box for {prompt}. "
            "Answer as [x0 y0, x1 y1] in normalised coordinates.", 24)
        numbers = [float(n) for n in re.findall(r"-?\d*\.?\d+", text)][:4]
        bbox = None
        if len(numbers) == 4:
            with rasterio.open(image_path) as dataset:
                width, height = dataset.width, dataset.height
            x0, y0, x1, y1 = (min(max(v, 0.0), 1.0) for v in numbers)
            bbox = [round(x0 * width), round(y0 * height),
                    round(x1 * width), round(y1 * height)]
        return {"prompt": prompt, "bbox": bbox, "raw_answer": text,
                "confidence": confidence, "demo_mode": False, "backend": self.name}


AREA_WORDS = ("how much", "percent", "%", "fraction", "proportion", "share",
              "how large", "extent", "what area", "how big")


class TrainedRSBackend(ModelBackend):
    """Real trained backend: ResNet-18 fine-tuned on EuroSAT Sentinel-2 imagery.

    The classifier labels every 64x64 tile of the image. VQA, captions and
    grounding boxes are composed from that land-cover map, so every answer is
    traceable to model probabilities (returned in the result for the trace).
    """

    name = "SatQuery-RS land-cover model (ResNet-18 fine-tuned on EuroSAT)"

    def __init__(self, classifier) -> None:
        self.classifier = classifier

    @staticmethod
    def _is_optical(image_path: str | Path) -> bool:
        with rasterio.open(image_path) as dataset:
            return dataset.count >= 3

    @staticmethod
    def _composition_text(result, top: int = 3) -> str:
        from .trained_models import FRIENDLY

        ranked = sorted(result.composition.items(), key=lambda kv: kv[1], reverse=True)
        parts = [f"{FRIENDLY[name]} ({share:.0%})" for name, share in ranked[:top]
                 if share >= 0.05]
        return ", ".join(parts) if parts else FRIENDLY[ranked[0][0]]

    def _base(self, result) -> dict:
        ranked = sorted(result.composition.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "demo_mode": False,
            "backend": self.name,
            "model_test_accuracy": self.classifier.test_accuracy,
            "land_cover": {k: round(v, 4) for k, v in ranked},
            "tiles": int(result.tile_probs.shape[0] * result.tile_probs.shape[1]),
            "cloud_share": round(result.cloud_share, 4),
        }

    @staticmethod
    def _cloud_note(result) -> str:
        if result.cloud_share < 0.05:
            return ""
        return (f" About {result.cloud_share:.0%} of the scene is cloud-covered and was "
                "not assessed.")

    @staticmethod
    def _all_cloud_text(result) -> str:
        return (f"The optical image is cloud-covered ({result.cloud_share:.0%} of the scene), "
                "so land cover cannot be seen in it.")

    def _sar_only(self, kind: str) -> dict:
        message = ("The land-cover model is trained on optical (RGB) imagery; this "
                   "single-band SAR image needs the SAR water tool instead.")
        return {kind: message, "confidence": 0.2, "demo_mode": False,
                "backend": self.name, "unsupported_modality": "sar"}

    def vqa(self, image_path: str | Path, question: str) -> dict:
        from .trained_models import FRIENDLY, match_group

        if not self._is_optical(image_path):
            return self._sar_only("answer")
        result = self.classifier.classify(image_path)
        data = self._base(result)
        if result.all_cloud:
            data.update(answer=self._all_cloud_text(result), confidence=0.2,
                        water_present=False, water_share=0.0, question_type="cloud")
            return data
        water_tiles = result.group_tile_prob(("River", "SeaLake")) >= 0.5
        data["water_present"] = bool(water_tiles.mean() >= 0.05)
        data["water_share"] = round(float(water_tiles.mean()), 4)

        q = question.lower().strip()
        group = match_group(q)
        dominant, dominant_share = result.dominant
        if group is None:
            answer = (f"The dominant land cover is {FRIENDLY[dominant]} "
                      f"(about {dominant_share:.0%} of the visible scene). "
                      f"Composition: {self._composition_text(result)}."
                      + self._cloud_note(result))
            data.update(answer=answer, confidence=round(dominant_share, 3),
                        question_type="dominant")
            return data

        label, classes = group
        tile_prob = result.group_tile_prob(classes)
        share = float((tile_prob >= 0.5).mean())
        present = share >= 0.05
        peak = float(tile_prob.max())
        if any(word in q for word in AREA_WORDS):
            data["question_type"] = "area"
            if present:
                answer = (f"{label.capitalize()} covers about {share:.0%} of the scene "
                          f"(model probability mass {result.group_share(classes):.0%}).")
            else:
                answer = f"No {label} was detected; it covers about 0% of the scene."
        else:
            data["question_type"] = "presence"
            if present:
                answer = f"Yes, {label} is present, covering about {share:.0%} of the scene."
            else:
                answer = (f"No {label} was detected; the scene is mainly "
                          f"{FRIENDLY[dominant]}.")
        confidence = peak if present else 1 - peak
        answer += self._cloud_note(result)
        data.update(answer=answer, confidence=round(min(max(confidence, 0.05), 0.99), 3),
                    target=label, target_share=round(share, 4), present=present)
        if label in {"water", "river", "sea or lake"}:
            data["water_present"] = present
        return data

    def caption(self, image_path: str | Path) -> dict:
        from .trained_models import FRIENDLY

        if not self._is_optical(image_path):
            return self._sar_only("caption")
        result = self.classifier.classify(image_path)
        data = self._base(result)
        if result.all_cloud:
            data.update(caption=self._all_cloud_text(result), confidence=0.2)
            return data
        dominant, share = result.dominant
        caption = (f"A satellite scene dominated by {FRIENDLY[dominant]} "
                   f"(about {share:.0%}); land cover: {self._composition_text(result, 4)}."
                   + self._cloud_note(result))
        data.update(caption=caption, confidence=round(share * (1 - result.cloud_share), 3))
        return data

    def ground(self, image_path: str | Path, prompt: str) -> dict:
        from skimage.measure import label as label_components

        from .trained_models import match_group

        if not self._is_optical(image_path):
            out = self._sar_only("message")
            out.update(prompt=prompt, bbox=None)
            return out
        result = self.classifier.classify(image_path)
        data = self._base(result)
        group = match_group(prompt)
        if group is None:
            dominant, _ = result.dominant
            group = (dominant, (dominant,))
        target, classes = group
        tile_prob = result.group_tile_prob(classes)
        flags = tile_prob >= 0.5
        if flags.any():
            components = label_components(flags, connectivity=1)
            sizes = np.bincount(components.ravel())[1:]
            region = components == (int(np.argmax(sizes)) + 1)
        else:
            region = tile_prob == tile_prob.max()
        rows, cols = np.nonzero(region)
        tile_h, tile_w = result.tile_size_px
        bbox = [round(cols.min() * tile_w), round(rows.min() * tile_h),
                round((cols.max() + 1) * tile_w), round((rows.max() + 1) * tile_h)]
        data.update(prompt=prompt, target=target, bbox=bbox,
                    image_size=list(result.image_size), found=bool(flags.any()),
                    confidence=round(float(tile_prob[region].mean()), 3))
        return data


def get_model_backend() -> ModelBackend:
    """Return the configured model backend.

    ``auto`` (default) uses the trained EuroSAT model when its weights exist,
    otherwise MockBackend. ``mock`` and ``qwen`` force those backends.
    """

    mode = os.getenv("SATQUERY_VLM_BACKEND", "auto").strip().lower()
    if mode in {"qwen", "qwenvl", "qwen-vl"}:
        return QwenVLBackend()
    if mode in {"auto", "trained", "resnet", "eurosat"}:
        from .trained_models import get_landcover

        classifier = get_landcover()
        if classifier is not None:
            return TrainedRSBackend(classifier)
    return MockBackend()
