import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s1.data import Stage1Dataset
from s1.deg import DEFAULT_DEG_NAMES
from s1.net import Stage1Net
from utils.ckpt import load_checkpoint
from utils.img import heatmap_tensor, make_labeled_grid
from utils.seed import set_seed


def infer_stage1_input_channels(ckpt):
    extra = ckpt.get("extra", {}) if isinstance(ckpt, dict) else {}
    if "stage1_input_channels" in extra:
        return int(extra["stage1_input_channels"])
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    weight = state.get("patch_embed.proj.weight", None)
    if torch.is_tensor(weight) and weight.dim() == 4:
        return int(weight.shape[1])
    return 7


def main():
    parser = argparse.ArgumentParser(description="可视化 Stage1 clean/deg 重建和退化作用场 M。")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--ir_dir", required=True)
    parser.add_argument("--vi_dir", required=True)
    parser.add_argument("--out_dir", default="runs/s1_vis")
    parser.add_argument("--num", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--single_deg", default="", help="可选：固定可视化某一个退化类别。")
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")
    deg_names = tuple(ckpt.get("extra", {}).get("deg_names", DEFAULT_DEG_NAMES))
    input_channels = infer_stage1_input_channels(ckpt)
    input_key = "stage1_input" if input_channels == 7 else "finit_deg"
    single_deg = args.single_deg or None
    if single_deg is not None and single_deg not in deg_names:
        raise ValueError(f"--single_deg={single_deg} 不在 deg_names={deg_names} 中")
    model = Stage1Net(in_channels=input_channels, k=len(deg_names)).to(device)
    load_checkpoint(args.ckpt, model=model, map_location=device)
    model.eval()

    dataset = Stage1Dataset(args.ir_dir, args.vi_dir, patch_size=args.patch_size, iter_num=args.num, deg_names=deg_names, single_deg=single_deg, return_sources=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i, batch in enumerate(loader):
            x = batch[input_key].to(device)
            if i == 0:
                print("[Stage1 vis] key shapes:")
                print(f"  input_key: {input_key}")
                print(f"  model input: {tuple(x.shape)}")
                print(f"  finit_deg: {tuple(batch['finit_deg'].shape)}")
            out = model(x)
            items = [
                ("ir_deg", batch["ir_deg"][0]),
                ("vi_deg", batch["vi_deg"][0]),
                ("finit_deg", batch["finit_deg"][0]),
                ("finit_clean", batch["finit_clean"][0]),
                ("clean_hat", out["clean_hat"][0]),
                ("deg_hat", out["deg_hat"][0]),
            ]
            for k, name in enumerate(deg_names):
                items.append((f"M_{name}", heatmap_tensor(out["M"][0:1, k:k + 1])))
            for k, name in enumerate(deg_names):
                items.append((f"GT_M_{name}", heatmap_tensor(batch["deg_map"][0:1, k:k + 1])))
            make_labeled_grid(items, out_dir / f"s1_{i:03d}.png")
            if i + 1 >= args.num:
                break
    print(f"[Stage1 vis] saved to {out_dir}")


if __name__ == "__main__":
    main()
