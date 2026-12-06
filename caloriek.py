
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


class CalorieK:
    def __init__(self, device=None):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = torch.device(device)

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
            repo_id="Dralkh/CalorieK",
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

    @torch.inference_mode()
    def predict(self, image_path):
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

        return {
            key: round(value, 1)
            for key, value in zip(keys, values)
        }


if __name__ == "__main__":
    import sys
    import json

    model = CalorieK()
    result = model.predict(sys.argv[1])

    print(json.dumps(result, indent=2))

