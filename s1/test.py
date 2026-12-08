import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s1.data import Stage1SingleImageDataset
from s1.deg import DEFAULT_DEG_NAMES
from s1.net import Stage1Net
from utils.ckpt import load_checkpoint
from utils.seed import set_seed


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    for batch in loader:
        image = batch["stage1_input"].to(device)
        scores = model(image)["M"].float().flatten(2)
        top_count = max(1, int(scores.size(-1) * 0.1))
        scores = scores.topk(top_count, dim=-1).values.mean(dim=-1)

        valid = batch["valid_mask"].to(device) > 0.5
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        prediction = scores.argmax(dim=1).cpu()
        target = batch["deg_label"].argmax(dim=1).cpu()
        indices = target * num_classes + prediction
        confusion += torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)

    true_positive = confusion.diag().float()
    support = confusion.sum(dim=1).float()
    predicted = confusion.sum(dim=0).float()
    present = support > 0
    precision = true_positive / predicted.clamp_min(1)
    recall = true_positive / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)

    metrics = {
        "accuracy": float(true_positive.sum() / confusion.sum().clamp_min(1)),
        "precision_macro": float(precision[present].mean()) if present.any() else 0.0,
        "recall_macro": float(recall[present].mean()) if present.any() else 0.0,
        "f1_macro": float(f1[present].mean()) if present.any() else 0.0,
    }
    return metrics, confusion


def main():
    parser = argparse.ArgumentParser(description="Evaluate Stage I degradation classification on synthesized single-degradation samples.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--ir_dir", required=True, help="Clean/grayscale infrared images")
    parser.add_argument("--vi_dir", required=True, help="Clean/RGB visible images")
    parser.add_argument("--out_csv", default="outputs/stage1_metrics.csv")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.ckpt, map_location="cpu")
    extra = checkpoint.get("extra", {}) if isinstance(checkpoint, dict) else {}
    input_channels = int(extra.get("input_channels", extra.get("stage1_input_channels", 3)))
    if input_channels != 3:
        raise ValueError(f"This evaluator expects the single_image Stage I checkpoint (3 input channels), got {input_channels}.")

    dataset = Stage1SingleImageDataset(
        args.ir_dir,
        args.vi_dir,
        patch_size=args.patch_size,
        iter_num=args.samples,
        deg_names=DEFAULT_DEG_NAMES,
        balanced_sampling=True,
        seed=args.seed,
        cross_pairs=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)
    model = Stage1Net(in_ch=3, k=len(DEFAULT_DEG_NAMES)).to(device)
    load_checkpoint(args.ckpt, model=model, map_location=device)
    model.eval()

    metrics, confusion = evaluate(model, loader, device, len(DEFAULT_DEG_NAMES))
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows((name, f"{value:.6f}") for name, value in metrics.items())
        writer.writerow([])
        writer.writerow(["class", "support", "precision", "recall", "f1"])
        tp = confusion.diag().float()
        support = confusion.sum(dim=1).float()
        predicted = confusion.sum(dim=0).float()
        for index, name in enumerate(DEFAULT_DEG_NAMES):
            p = float(tp[index] / predicted[index]) if predicted[index] else 0.0
            r = float(tp[index] / support[index]) if support[index] else 0.0
            f = 2 * p * r / (p + r) if p + r else 0.0
            writer.writerow([name, int(support[index]), f"{p:.6f}", f"{r:.6f}", f"{f:.6f}"])

    print(f"[Stage1 test] samples={int(confusion.sum())}, classes={len(DEFAULT_DEG_NAMES)}, device={device}")
    for name, value in metrics.items():
        print(f"[Stage1 test] {name}={value:.4f}")
    print(f"[Stage1 test] metrics={out_path.resolve()}")


if __name__ == "__main__":
    main()
