import argparse
import csv
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s1.deg import DEFAULT_DEG_NAMES
from s1.condition import build_stage1_condition, infer_stage1_mode_from_checkpoint
from s1.net import Stage1Net
from s2.data import load_pair_as_tensors, pair_image_paths
from s2.model import DRFusionNoJOCNet
from s2.net import S2Net
from utils.ckpt import load_checkpoint
from utils.img import pad_to_multiple, save_tensor_image
from utils.seed import set_seed


def parse_fixed_degs(fixed_degs):
    if fixed_degs is None:
        return []
    if isinstance(fixed_degs, (list, tuple)):
        return [str(x).strip() for x in fixed_degs if str(x).strip()]
    return [x.strip() for x in str(fixed_degs).replace("+", ",").split(",") if x.strip()]


def spatial_topk_mean(m, frac=0.1):
    b, k, h, w = m.shape
    topn = max(1, int(math.ceil(h * w * frac)))
    return m.flatten(2).topk(topn, dim=2).values.mean(dim=2)


def safe_name(text):
    return str(text).replace("\\", "_").replace("/", "_").replace(":", "_").replace("*", "_").replace("?", "_").replace('"', "_").replace("<", "_").replace(">", "_").replace("|", "_").replace(" ", "")


def make_fixed_route(ir_pad, deg_names, fixed_degs, device):
    deg_list = parse_fixed_degs(fixed_degs)
    if len(deg_list) == 0:
        raise ValueError("route_mode=fixed 时必须提供 --fixed_degs，例如 --fixed_degs vi_noise,ir_noise")

    for deg in deg_list:
        if deg not in deg_names:
            raise ValueError(f"fixed_deg={deg} 不在 deg_names={deg_names} 中")

    b, _, h, w = ir_pad.shape
    mh = max(1, h // 4)
    mw = max(1, w // 4)

    m = torch.zeros(b, len(deg_names), mh, mw, device=device, dtype=ir_pad.dtype)
    route_label = torch.zeros(b, len(deg_names), device=device, dtype=ir_pad.dtype)

    for deg in deg_list:
        expert_id = deg_names.index(deg)
        m[:, expert_id] = 1.0
        route_label[:, expert_id] = 1.0

    return m, route_label


def load_stage1_for_test(stage1_ckpt, deg_names, device):
    if not stage1_ckpt:
        raise ValueError("route_mode=stage1 时必须提供 --stage1_ckpt")

    ckpt = torch.load(stage1_ckpt, map_location="cpu")
    extra = ckpt.get("extra", {}) if isinstance(ckpt, dict) else {}

    stage1_deg_names = tuple(extra.get("deg_names", deg_names))
    if tuple(stage1_deg_names) != tuple(deg_names):
        raise ValueError(
            "Stage1 和 Stage2 的退化类别不一致，不能用 Stage1 M 做路由。\n"
            f"Stage1 deg_names={stage1_deg_names}\n"
            f"Stage2 deg_names={deg_names}"
        )

    stage1_mode, input_channels = infer_stage1_mode_from_checkpoint(ckpt)
    model = Stage1Net(in_channels=input_channels, k=len(deg_names)).to(device)
    load_checkpoint(stage1_ckpt, model=model, map_location=device)

    model.stage1_mode = stage1_mode
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    print(f"[Stage2 test] loaded frozen Stage1: {stage1_ckpt}")
    print(f"[Stage2 test] Stage1 mode={stage1_mode}, input_channels={input_channels}")

    return model


def make_stage1_route(stage1, ir_pad, vi_pad, target_size, deg_names, debug=False):
    """
    当前新方案：
    1. StageI 是 single-image degradation field predictor；
    2. IR 和 VI 分别送入 StageI；
    3. 合并为 [B,10,h,w] 的 M；
    4. route_label=None，让 StageII 内部根据 M 做 global top-k routing。
    """
    with torch.no_grad():
        m = build_stage1_condition(
            stage1,
            ir_pad,
            vi_pad,
            stage1_mode=getattr(stage1, "stage1_mode", "auto"),
            target_size=target_size,
        )

    if not torch.is_tensor(m):
        raise TypeError(f"build_stage1_condition 必须返回 Tensor，当前类型={type(m)}")

    if m.dim() != 4:
        raise RuntimeError(f"StageI M 必须是 4D Tensor [B,K,H,W]，当前 shape={tuple(m.shape)}")

    if m.size(1) != len(deg_names):
        raise RuntimeError(
            f"StageI M 通道数错误，必须是 {len(deg_names)}，当前 shape={tuple(m.shape)}。"
            "如果变成 20 通道，说明错误地 concat 了 M_vi_all 和 M_ir_all。"
        )

    if m.shape[-2:] != tuple(target_size):
        raise RuntimeError(f"StageI M spatial size 错误，期望 {target_size}，当前 {tuple(m.shape[-2:])}")

    if debug:
        print(f"[Stage2 test] StageI merged M shape={tuple(m.shape)}")
        scores = spatial_topk_mean(m, frac=0.1)
        topk = min(5, scores.size(1))
        vals, ids = scores[0].topk(topk)
        names = [deg_names[i] for i in ids.detach().cpu().tolist()]
        print(f"[Stage2 test] StageI M top-{topk}: {list(zip(names, vals.detach().cpu().tolist()))}")

    return m, None


def describe_route(prefix, deg_names, m=None, route_label=None, outputs=None, max_active=3):
    print(prefix)
    print(f"  M is None: {m is None}")
    print(f"  route_label is None: {route_label is None}")

    if m is not None:
        print(f"  M shape: {tuple(m.shape)}")
        print(f"  M channel mean: {m.mean(dim=(0, 2, 3)).detach().cpu().tolist()}")

        scores = spatial_topk_mean(m, frac=0.1)
        topk = min(max(5, max_active), scores.size(1))
        vals, ids = scores[0].topk(topk)
        names = [deg_names[i] for i in ids.detach().cpu().tolist()]
        print(f"  M top-{topk}: {list(zip(names, vals.detach().cpu().tolist()))}")

    if route_label is not None:
        active_ids = torch.nonzero(route_label[0] > 0, as_tuple=False).flatten().detach().cpu().tolist()
        active_names = [deg_names[i] for i in active_ids]
        print(f"  route_label: {route_label.detach().cpu().tolist()}")
        print(f"  route active experts: {active_ids}, names={active_names}")

    if outputs is not None:
        selected = outputs.get("selected_expert_ids", None)
        computed = outputs.get("computed_expert_ids", None)
        print(f"  selected expert ids: {selected}")
        print(f"  selected expert names: {[[deg_names[i] for i in row] for row in selected] if selected is not None else None}")
        print(f"  computed expert ids: {computed}")


def write_route_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "index",
        "ir_name",
        "vi_name",
        "route_mode",
        "selected_ids",
        "selected_names",
        "m_top_ids",
        "m_top_names",
        "m_top_scores",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run Stage II fusion inference with predicted or explicitly selected degradation routing.")

    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--stage1_ckpt", required=True)

    parser.add_argument("--ir_dir", required=True)
    parser.add_argument("--vi_dir", required=True)
    parser.add_argument("--out_dir", default="outputs/stage2_test")

    parser.add_argument("--route_mode", choices=["none", "fixed", "stage1"], default="stage1")
    parser.add_argument("--fixed_degs", default="vi_lowlight,ir_noise", help="Comma- or plus-separated degradation identifiers for fixed routing.")

    parser.add_argument("--step_number", type=int, default=0, help="Use the value stored in the checkpoint when set to 0.")
    parser.add_argument("--max_active", type=int, default=0, help="Use the value stored in the checkpoint when set to 0.")
    parser.add_argument("--save_mask", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max_images", type=int, default=0, help="0 processes all paired images.")

    args = parser.parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    extra = ckpt.get("extra", {}) if isinstance(ckpt, dict) else {}

    deg_names = tuple(extra.get("deg_names", DEFAULT_DEG_NAMES))
    phase = extra.get("phase", "mixed")
    step_number = args.step_number or int(extra.get("step_number", 3))
    max_active = args.max_active or int(extra.get("max_active", 3))

    use_conflict = bool(extra.get("use_conflict", phase == "mixed"))

    if phase in ("single", "single_all"):
        max_active = 1
        use_conflict = False

    fixed_deg_list = parse_fixed_degs(args.fixed_degs)
    if args.route_mode == "fixed":
        if len(fixed_deg_list) == 0:
            raise ValueError("route_mode=fixed 时必须提供 --fixed_degs")
        for deg in fixed_deg_list:
            if deg not in deg_names:
                raise ValueError(f"fixed_deg={deg} 不在 checkpoint deg_names={deg_names} 中")

    s2net = S2Net(
        in_ch=7,
        out_ch=7,
        k=len(deg_names),
        max_active=max_active,
        use_conflict=use_conflict,
    )
    model = DRFusionNoJOCNet(T=step_number, unet=s2net).to(device)
    load_checkpoint(args.ckpt, model=model, map_location=device)
    model.eval()

    stage1 = None
    if args.route_mode == "stage1":
        stage1 = load_stage1_for_test(args.stage1_ckpt, deg_names, device)

    pairs = pair_image_paths(args.ir_dir, args.vi_dir)
    if args.max_images and args.max_images > 0:
        pairs = pairs[: args.max_images]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_dir = out_dir / "mask"
    if args.save_mask:
        mask_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage2 test] ckpt={args.ckpt}")
    print(f"[Stage2 test] epoch={ckpt.get('epoch') if isinstance(ckpt, dict) else None}, best_metric={ckpt.get('best_metric') if isinstance(ckpt, dict) else None}")
    print(f"[Stage2 test] deg_names={deg_names}")
    print(f"[Stage2 test] phase={phase}, step_number={step_number}, max_active={max_active}")
    print(f"[Stage2 test] CNCM={use_conflict}; CA is not part of this model")
    print(f"[Stage2 test] route_mode={args.route_mode}, fixed_degs={fixed_deg_list if args.route_mode == 'fixed' else None}")
    print(f"[Stage2 test] pairs={len(pairs)}, device={device}, out_dir={out_dir}")

    route_rows = []

    with torch.no_grad():
        for idx, (ir_path, vi_path) in enumerate(pairs):
            ir, vi = load_pair_as_tensors(ir_path, vi_path)
            ir = ir.unsqueeze(0).to(device)
            vi = vi.unsqueeze(0).to(device)

            ir_pad, orig_hw = pad_to_multiple(ir, 4)
            vi_pad, _ = pad_to_multiple(vi, 4)

            m_h = max(1, ir_pad.shape[-2] // 4)
            m_w = max(1, ir_pad.shape[-1] // 4)
            target_size = (m_h, m_w)

            if args.route_mode == "fixed":
                m, route_label = make_fixed_route(ir_pad, deg_names, args.fixed_degs, device)
            elif args.route_mode == "stage1":
                m, route_label = make_stage1_route(
                    stage1,
                    ir_pad,
                    vi_pad,
                    target_size=target_size,
                    deg_names=deg_names,
                    debug=(idx == 0),
                )
            else:
                m, route_label = None, None

            out = model(
                ir_pad,
                vi_pad,
                M=m,
                route_label=route_label,
                return_dict=True,
                debug_shapes=(idx == 0),
            )

            if idx == 0:
                describe_route(
                    f"[Stage2 test] first image: {ir_path.name}",
                    deg_names,
                    m=m,
                    route_label=route_label,
                    outputs=out,
                    max_active=max_active,
                )

            fused = out["fused_rgb"].clamp(0.0, 1.0)
            h, w = orig_hw
            fused = fused[:, :, :h, :w]
            save_tensor_image(fused[0], out_dir / ir_path.name)

            if args.save_mask and "mask" in out:
                mask = out["mask"].clamp(0.0, 1.0)[:, :, :h, :w]
                save_tensor_image(mask[0], mask_dir / ir_path.name)

            selected = out.get("selected_expert_ids", None)
            selected_ids = selected[0] if selected is not None and len(selected) > 0 else []
            selected_names = [deg_names[i] for i in selected_ids]

            m_top_ids = []
            m_top_names = []
            m_top_scores = []
            if m is not None:
                scores = spatial_topk_mean(m, frac=0.1)
                topk = min(max_active, scores.size(1))
                vals, ids = scores[0].topk(topk)
                m_top_ids = ids.detach().cpu().tolist()
                m_top_names = [deg_names[i] for i in m_top_ids]
                m_top_scores = [float(x) for x in vals.detach().cpu().tolist()]

            route_rows.append(
                {
                    "index": idx,
                    "ir_name": ir_path.name,
                    "vi_name": vi_path.name,
                    "route_mode": args.route_mode,
                    "selected_ids": "+".join(map(str, selected_ids)),
                    "selected_names": "+".join(selected_names),
                    "m_top_ids": "+".join(map(str, m_top_ids)),
                    "m_top_names": "+".join(m_top_names),
                    "m_top_scores": "+".join([f"{x:.6f}" for x in m_top_scores]),
                }
            )

    write_route_csv(out_dir / "route_predictions.csv", route_rows)

    print(f"[Stage2 test] saved fused images to: {out_dir}")
    print(f"[Stage2 test] saved route predictions to: {out_dir / 'route_predictions.csv'}")


if __name__ == "__main__":
    main()
