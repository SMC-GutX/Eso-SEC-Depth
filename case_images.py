from pathlib import Path

import torch
from PIL import Image
from torch import nn

CLASS_NAMES = ("M", "SM")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def image_paths(case_dir: Path) -> list[Path]:
    paths = sorted(
        path for path in case_dir.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    )
    if not paths:
        raise ValueError(f"No supported images in {case_dir}")
    return paths


@torch.no_grad()
def encode_case(
    paths: list[Path],
    encoder: nn.Module,
    transform,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    chunks = []
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        batch = torch.stack(images).to(device)
        chunks.append(encoder(batch).float().cpu())
    return torch.cat(chunks)
