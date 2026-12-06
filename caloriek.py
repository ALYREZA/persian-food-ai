"""CalorieK whole-image nutrition estimation with persistent loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageOps
from transformers import (
    AutoImageProcessor,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from huggingface_hub import hf_hub_download


# Official CalorieK conformal half-width for 90% calorie intervals (kcal).
# Sourced from Dralkh/CalorieK calibration.json on the model card.
DEFAULT_CALORIE_INTERVAL_HALF_WIDTH = 119.0
CALORIEK_REPO = "Dralkh/CalorieK"

_MODEL_CACHE: dict[str, "CalorieK"] = {}


def adapt_vision_state_dict(state_dict, model):
    """Map CalorieK keys onto the installed transformers layout."""
    model_keys = model.state_dict().keys()
    sample = next(iter(state_dict))

    needs_prefix = (
        sample.startswith("embeddings.")
        and any(key.startswith("vision_model.") for key in model_keys)
    )
    if needs_prefix:
        return {
            f"vision_model.{key}": value
            for key, value in state_dict.items()
        }

    has_extra_prefix = (
        sample.startswith("vision_model.")
        and not any(key.startswith("vision_model.") for key in model_keys)
    )
    if has_extra_prefix:
        return {
            key.removeprefix("vision_model."): value
            for key, value in state_dict.items()
        }

    return state_dict


class NutritionHead(nn.Module):
    def __init__(self, input_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 768),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 5)
        )

    def forward(self, x):
        return F.softplus(self.net(x))


def resolve_device(device: str | None = None) -> torch.device:
    """Pick an inference device; prefer CUDA, then MPS, then CPU."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_calibration_half_width(
    repo_id: str = CALORIEK_REPO,
) -> float:
    """Load calorie interval half-width from hub calibration.json when present."""
    try:
        path = hf_hub_download(repo_id=repo_id, filename="calibration.json")
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in (
            "calorie_interval_half_width",
            "half_width",
            "radius",
            "qhat",
        ):
            if key in payload and payload[key] is not None:
                return float(payload[key])
        # Some calibration files nest values.
        if isinstance(payload.get("calories"), dict):
            nested = payload["calories"]
            for key in ("half_width", "radius", "qhat"):
                if key in nested:
                    return float(nested[key])
    except Exception:
        pass
    return DEFAULT_CALORIE_INTERVAL_HALF_WIDTH


class CalorieK:
    def __init__(self, device=None, *, load_calibration: bool = True):
        self.device = resolve_device(device)

        print(f"Loading CalorieK on {self.device}...")

        base_model = "google/siglip2-base-patch16-224"

        # transformers 4.57+ resolves this hub id to SiglipConfig
        # (dual encoder). SiglipVisionModel needs SiglipVisionConfig.
        self.processor = AutoImageProcessor.from_pretrained(
            base_model,
            use_fast=True,
        )

        vision_config = SiglipVisionConfig.from_pretrained(
            base_model
        )
        self.vision = SiglipVisionModel.from_pretrained(
            base_model,
            config=vision_config,
        )

        self.head = NutritionHead()

        checkpoint = hf_hub_download(
            repo_id=CALORIEK_REPO,
            filename="caloriek.pt"
        )

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        vision_state = adapt_vision_state_dict(
            state["vision_state"],
            self.vision,
        )
        self.vision.load_state_dict(vision_state)
        self.head.load_state_dict(state["head_state"])

        self.vision.to(self.device).eval()
        self.head.to(self.device).eval()

        self.calorie_interval_half_width = (
            load_calibration_half_width()
            if load_calibration
            else DEFAULT_CALORIE_INTERVAL_HALF_WIDTH
        )

    @torch.inference_mode()
    def predict(self, image_path) -> dict[str, Any]:
        image = ImageOps.exif_transpose(
            Image.open(image_path)
        ).convert("RGB")

        pixels = self.processor(
            images=image,
            return_tensors="pt"
        ).pixel_values.to(self.device)

        output = self.vision(pixel_values=pixels)

        features = output.pooler_output
        if features is None:
            features = output.last_hidden_state[:, 0]

        values = self.head(features.float())[0].cpu().tolist()

        keys = [
            "calories_kcal",
            "weight_g",
            "protein_g",
            "carbohydrates_g",
            "fat_g"
        ]

        point = {
            key: round(value, 1)
            for key, value in zip(keys, values)
        }
        half = float(self.calorie_interval_half_width)
        low = max(0.0, point["calories_kcal"] - half)
        high = point["calories_kcal"] + half
        point.update({
            "calories_interval_kcal": {
                "low": round(low, 1),
                "high": round(high, 1),
                "level": 0.90,
                "method": "caloriek_conformal",
                "half_width": half,
            },
            "estimation_scope": "whole_image",
            "model": CALORIEK_REPO,
            "device": str(self.device),
        })
        return point


def get_caloriek(
    device: str | None = None,
    *,
    force_reload: bool = False,
) -> CalorieK:
    """Return a process-wide CalorieK singleton for the resolved device."""
    resolved = str(resolve_device(device))
    cached = _MODEL_CACHE.get(resolved)
    if cached is not None and not force_reload:
        return cached
    model = CalorieK(device=resolved)
    _MODEL_CACHE[resolved] = model
    return model


def clear_caloriek_cache() -> None:
    """Drop cached CalorieK instances (tests / memory pressure)."""
    _MODEL_CACHE.clear()


if __name__ == "__main__":
    import sys

    model = get_caloriek()
    result = model.predict(sys.argv[1])
    print(json.dumps(result, indent=2))
