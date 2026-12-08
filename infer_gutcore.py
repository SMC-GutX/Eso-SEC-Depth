"""Classify a case with GutCore and a trained ABMIL head."""

import argparse
import json
from pathlib import Path

import torch

from abmil import ABMIL
from case_images import CLASS_NAMES, encode_case, image_paths


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True, help="ABMIL checkpoint from training")
    parser.add_argument("--encoder-weights", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.image_batch_size < 1:
        parser.error("--image-batch-size must be positive")

    from gutcore import build_transform, load_encoder

    paths = image_paths(args.case_dir)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    attention_dim, feature_dim = state["pooling.attention.0.weight"].shape
    device = torch.device(args.device)
    head = ABMIL(feature_dim, attention_dim)
    head.load_state_dict(state)
    head = head.to(device).eval()

    encoder = load_encoder(weights=args.encoder_weights, device=str(device)).eval()
    features = encode_case(paths, encoder, build_transform(), device, args.image_batch_size)
    probabilities = head(features.to(device)).softmax(dim=0).tolist()
    scores = dict(zip(CLASS_NAMES, probabilities))
    print(json.dumps({"prediction": max(scores, key=scores.get), "probabilities": scores}))


if __name__ == "__main__":
    main()
