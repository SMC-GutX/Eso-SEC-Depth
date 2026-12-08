"""Run case-level inference with a fine-tuned GastroNet-5M checkpoint."""

import argparse
import json
from math import isqrt
from pathlib import Path

import torch
from timm import create_model
from torchvision import transforms

from abmil import ABMIL
from case_images import CLASS_NAMES, encode_case, image_paths


def load_study_model(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "encoder.pos_embed" not in state:
        raise ValueError("Expected a full GastroNet-5M ABMIL model state dict.")
    encoder_state = {
        name.removeprefix("encoder."): value
        for name, value in state.items() if name.startswith("encoder.")
    }
    head_state = {name: value for name, value in state.items() if not name.startswith("encoder.")}

    # The register-token timm variant stores the class position in the class token.
    positions = encoder_state.pop("pos_embed")
    patch_count = positions.shape[1] - 1
    grid_size = isqrt(patch_count)
    if grid_size == 0 or grid_size ** 2 != patch_count:
        raise ValueError("Expected a square positional embedding grid.")
    image_size = 14 * grid_size
    encoder_state["cls_token"] = encoder_state["cls_token"] + positions[:, :1]
    encoder_state["pos_embed"] = positions[:, 1:]
    encoder_state["reg_token"] = encoder_state.pop("register_tokens")
    encoder_state.pop("mask_token", None)

    attention_dim, feature_dim = head_state["pooling.attention.0.weight"].shape
    with torch.device("meta"):
        encoder = create_model(
            "vit_base_patch14_reg4_dinov2", pretrained=False, img_size=image_size, num_classes=0
        )
        head = ABMIL(feature_dim, attention_dim)
    encoder.load_state_dict(encoder_state, assign=True)
    head.load_state_dict(head_state, assign=True)

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return encoder.float().to(device).eval(), head.float().to(device).eval(), transform


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.image_batch_size < 1:
        parser.error("--image-batch-size must be positive")

    paths = image_paths(args.case_dir)
    device = torch.device(args.device)
    encoder, head, transform = load_study_model(args.checkpoint, device)
    features = encode_case(paths, encoder, transform, device, args.image_batch_size)
    probabilities = head(features.to(device)).softmax(dim=0).tolist()
    scores = dict(zip(CLASS_NAMES, probabilities))
    print(json.dumps({"prediction": max(scores, key=scores.get), "probabilities": scores}))


if __name__ == "__main__":
    main()
