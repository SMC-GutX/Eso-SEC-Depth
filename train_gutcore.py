"""Train an ABMIL classifier on frozen GutCore image embeddings."""

import argparse
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from abmil import ABMIL
from case_images import CLASS_NAMES, encode_case, image_paths

SEED = 0


@dataclass(frozen=True)
class Case:
    directory: Path
    label: int


def discover_cases(root: Path) -> list[Case]:
    cases = []
    case_ids = set()
    directories = set()
    for label, name in enumerate(CLASS_NAMES):
        for directory in sorted((root / name).iterdir()):
            if directory.name.startswith(".") or not directory.is_dir():
                continue
            resolved = directory.resolve()
            if directory.name in case_ids or resolved in directories:
                raise ValueError(f"Duplicate case directory or ID: {directory.name}")
            image_paths(directory)
            cases.append(Case(directory, label))
            case_ids.add(directory.name)
            directories.add(resolved)
    return cases


def split_cases(cases: list[Case]) -> dict[str, list[Case]]:
    rng = np.random.default_rng(SEED)
    m = [case for case in cases if case.label == 0]
    sm = [case for case in cases if case.label == 1]
    total = len(cases)
    if total < 4 or not m or not sm:
        raise ValueError("Need at least four cases and both labels for a three-way split.")

    holdout = max(1, (total + 5) // 10)
    sizes = [total - 2 * holdout, holdout, holdout]
    minimums = [1, 1, 1] if min(len(m), len(sm)) >= 3 and holdout >= 2 else [1, 0, 0]
    sm_counts = minimums.copy()
    # Allocate SM cases toward their proportional quotas while reserving M slots.
    for _ in range(len(sm) - sum(sm_counts)):
        eligible = (i for i, size in enumerate(sizes) if sm_counts[i] < size - minimums[i])
        index = max(eligible, key=lambda i: sizes[i] * len(sm) - total * sm_counts[i])
        sm_counts[index] += 1

    rng.shuffle(m)
    rng.shuffle(sm)
    splits = {}
    m_start = sm_start = 0
    for name, size, sm_count in zip(("train", "val", "test"), sizes, sm_counts):
        m_end, sm_end = m_start + size - sm_count, sm_start + sm_count
        splits[name] = sorted(m[m_start:m_end] + sm[sm_start:sm_end], key=lambda case: case.directory)
        m_start, sm_start = m_end, sm_end
    return splits


@torch.no_grad()
def evaluate(head, bags, labels, device):
    head.eval()
    logits = torch.stack([head(bag.to(device)).cpu() for bag in bags])
    return cross_entropy(logits, labels).item(), logits.softmax(dim=1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/gutcore"))
    parser.add_argument("--encoder-weights", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if min(args.image_batch_size, args.epochs, args.patience) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Batch size, epochs, patience, and learning rate must be positive and finite.")

    from gutcore import build_transform, load_encoder

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    splits = split_cases(discover_cases(args.data_dir))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        name: [case.directory.relative_to(args.data_dir).as_posix() for case in cases]
        for name, cases in splits.items()
    }
    (args.output / "splits.json").write_text(json.dumps(manifest, indent=2) + "\n")

    device = torch.device(args.device)
    encoder = load_encoder(weights=args.encoder_weights, device=str(device)).eval().requires_grad_(False)
    transform = build_transform()

    def encode_split(name):
        bags = [
            encode_case(image_paths(case.directory), encoder, transform, device, args.image_batch_size)
            for case in splits[name]
        ]
        return bags, torch.tensor([case.label for case in splits[name]])

    train_bags, train_labels = encode_split("train")
    val_bags, val_labels = encode_split("val")
    train_labels = train_labels.to(device)
    head = ABMIL(train_bags[0].shape[1], attention_dim=128).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    checkpoint = args.output / "best_head.pt"
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        head.train()
        for index in rng.permutation(len(train_bags)):
            optimizer.zero_grad(set_to_none=True)
            logits = head(train_bags[index].to(device))
            loss = cross_entropy(logits, train_labels[index])
            loss.backward()
            optimizer.step()

        val_loss, _ = evaluate(head, val_bags, val_labels, device)
        if not isfinite(val_loss):
            raise RuntimeError("Validation loss is not finite.")
        print(f"Epoch {epoch}  validation loss {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save(head.state_dict(), checkpoint)
        if epoch - best_epoch >= args.patience:
            break

    head.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    del train_bags, val_bags
    test_bags, test_labels = encode_split("test")
    test_loss, test_probabilities = evaluate(head, test_bags, test_labels, device)
    np.savez_compressed(
        args.output / "predictions.npz",
        case_ids=[case.directory.name for case in splits["test"]],
        y_true=test_labels.numpy(),
        y_prob=test_probabilities,
        class_names=CLASS_NAMES,
    )
    accuracy = np.mean(test_probabilities.argmax(axis=1) == test_labels.numpy())
    print(f"Best validation epoch {best_epoch}  test loss {test_loss:.4f}  test accuracy {accuracy:.4f}")


if __name__ == "__main__":
    main()
