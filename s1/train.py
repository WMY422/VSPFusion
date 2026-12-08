import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CROSS_WEIGHT = 0.05
CROSS_INTERVAL = 4

from s1.data import Stage1Dataset, Stage1SingleImageDataset
from s1.deg import DEFAULT_DEG_NAMES
from s1.loss import Stage1Loss, topk_mean
from s1.net import Stage1Net
from utils.ckpt import load_checkpoint, save_checkpoint
from utils.img import make_labeled_grid
from utils.seed import set_seed


def split_outputs(out, batch_size):
    """
    Stage1 为了做交叉重建，会把 A/B 两组样本 cat 后一起前向。
    这里把模型输出重新拆成 A 组输出和 B 组输出。
    """
    out_a = {}
    out_b = {}
    for key, value in out.items():
        out_a[key] = value[:batch_size]
        out_b[f"{key}_b"] = value[batch_size:]
    out_a.update(out_b)
    return out_a


def map_to_gray_vis(x):
    """
    x: [1, 1, H, W] / [1, H, W] / [H, W]
    M 和 GT_M 本身就是 [0,1] 的绝对响应强度。
    这里不做单图 min-max，避免把很弱的响应错误显示得很亮。
    """
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(0)
    return x.clamp(0, 1).repeat(1, 3, 1, 1)[0]


def save_vis(path, outputs, batch, deg_names):
    """
    保存 Stage1 可视化：
    输入退化图、干净图、重建结果、预测 M、GT_M。
    """
    items = [
        ("finit_deg", batch["finit_deg"][0]),
        ("finit_clean", batch["finit_clean"][0]),
        ("clean_hat", outputs["clean_hat"][0].detach().cpu()),
        ("deg_hat", outputs["deg_hat"][0].detach().cpu()),
    ]

    for i, name in enumerate(deg_names):
        items.append(
            (
                f"M_{name}",
                map_to_gray_vis(outputs["M"][0:1, i:i + 1].detach().cpu()),
            )
        )

    for i, name in enumerate(deg_names):
        items.append(
            (
                f"GT_M_{name}",
                map_to_gray_vis(batch["deg_map"][0:1, i:i + 1]),
            )
        )

    make_labeled_grid(items, path)


def init_field_stats(k):
    """
    初始化每类退化场 M 的统计量。
    统一放在 CPU，避免训练中 GPU/CPU 张量混加。
    """
    return {
        "pos_sum": torch.zeros(k),
        "pos_cnt": torch.zeros(k),
        "neg_sum": torch.zeros(k),
        "neg_cnt": torch.zeros(k),
        "gt_pos_sum": torch.zeros(k),
        "gt_pos_cnt": torch.zeros(k),
        "top1_correct": torch.tensor(0.0),
        "top1_total": torch.tensor(0.0),
    }


@torch.no_grad()
def update_field_stats(stats, m, deg_map, label, valid_mask=None):
    """
    统计每类 M 的正负响应。

    m:
        B×K×h×w，Stage1 预测的 M，要求是概率值。
    deg_map:
        B×K×h×w，弱监督 GT map。
    label:
        B×K，多标签退化类别标签。当前单退化训练中每行通常只有一个 1。
    """
    m = m.detach().float().cpu()
    deg_map = deg_map.detach().float().cpu()
    label = label.detach().float().cpu()
    if valid_mask is None:
        valid = torch.ones_like(label, dtype=torch.bool)
    else:
        valid = valid_mask.detach().float().cpu() > 0.5

    score = topk_mean(m)          # B×K
    gt_score = topk_mean(deg_map) # B×K

    pos = (label > 0.5) & valid
    neg = (label <= 0.5) & valid

    stats["pos_sum"] += (score * pos.float()).sum(dim=0)
    stats["pos_cnt"] += pos.float().sum(dim=0)

    stats["neg_sum"] += (score * neg.float()).sum(dim=0)
    stats["neg_cnt"] += neg.float().sum(dim=0)

    stats["gt_pos_sum"] += (gt_score * pos.float()).sum(dim=0)
    stats["gt_pos_cnt"] += pos.float().sum(dim=0)

    # 当前是单退化训练，所以可以用 top1 accuracy 粗略检查 M 是否选对退化类别。
    masked_score = score.masked_fill(~valid, -1.0)
    target = label.argmax(dim=1)
    pred = masked_score.argmax(dim=1)
    stats["top1_correct"] += (pred == target).float().sum()
    stats["top1_total"] += torch.tensor(float(label.size(0)))


def print_field_stats(stats, deg_names, prefix="[Stage1][FieldStats]"):
    """
    打印每类退化场 M 的响应情况。
    重点看：
    pos 是否逐渐升高；
    neg 是否保持低；
    margin=pos-neg 是否逐渐变大；
    pos_cnt 是否每类均衡。
    """
    eps = 1e-8
    print(prefix)

    correct = float(stats["top1_correct"])
    total = float(stats["top1_total"])
    acc = correct / max(total, 1.0)
    print(f"  top1_acc={acc:.4f} ({int(correct)}/{int(total)})")

    for i, name in enumerate(deg_names):
        pos_cnt = float(stats["pos_cnt"][i])
        neg_cnt = float(stats["neg_cnt"][i])

        pos_mean = float(stats["pos_sum"][i] / (stats["pos_cnt"][i] + eps))
        neg_mean = float(stats["neg_sum"][i] / (stats["neg_cnt"][i] + eps))
        gt_pos_mean = float(stats["gt_pos_sum"][i] / (stats["gt_pos_cnt"][i] + eps))
        margin = pos_mean - neg_mean

        print(
            f"  {i:02d} {name:<14s} "
            f"pos={pos_mean:.4f} neg={neg_mean:.4f} "
            f"margin={margin:.4f} gt_pos={gt_pos_mean:.4f} "
            f"pos_cnt={int(pos_cnt)} neg_cnt={int(neg_cnt)}"
        )


def get_log_value(logs, key, default=0.0):
    """
    兼容不同版本 Stage1Loss。
    如果 logs 里没有某个字段，就返回 default，避免打印时报错。
    """
    value = logs.get(key, None)
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def main():
    parser = argparse.ArgumentParser(description="训练 Stage1 空间退化作用场。")
    parser.add_argument("--mode", choices=["single_image", "legacy7ch"], default="single_image")
    parser.add_argument("--ir_dir", required=True)
    parser.add_argument("--vi_dir", required=True)
    parser.add_argument("--save_dir", default="runs/s1_single")
    parser.add_argument("--resume", default="", help="resume from a Stage-I checkpoint")
    parser.add_argument("--input_channels", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--iter_num", type=int, default=None)
    parser.add_argument(
        "--single_deg",
        default="",
        help="可选：固定训练某一个退化类别；为空时使用 10 类单退化均衡采样。",
    )
    parser.add_argument("--vis_interval", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument(
        "--disable_balanced_sampling",
        action="store_true",
        help="关闭 10 类均衡采样，退回完全随机采样。",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    deg_names = tuple(DEFAULT_DEG_NAMES)
    single_deg = args.single_deg or None

    if single_deg is not None and single_deg not in deg_names:
        raise ValueError(f"--single_deg={single_deg} 不在 deg_names={deg_names} 中")

    if args.mode == "single_image":
        if args.input_channels != 3:
            raise ValueError("StageI single_image 模式固定使用 3 通道输入，请设置 --input_channels 3。")
        dataset = Stage1SingleImageDataset(args.ir_dir, args.vi_dir, patch_size=args.patch_size, iter_num=args.iter_num, deg_names=deg_names, single_deg=single_deg, balanced_sampling=not args.disable_balanced_sampling, seed=args.seed, cross_pairs=True)
        input_channels = 3
    else:
        dataset = Stage1Dataset(args.ir_dir, args.vi_dir, patch_size=args.patch_size, iter_num=args.iter_num, deg_names=deg_names, single_deg=single_deg, balanced_sampling=not args.disable_balanced_sampling, seed=args.seed)
        input_channels = 7

    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=True,
    )

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    model = Stage1Net(in_channels=input_channels, k=len(deg_names)).to(device)
    criterion = Stage1Loss(lambda_res=0.0, lambda_cross=CROSS_WEIGHT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"[Stage1] deg_names={deg_names}")
    print(f"[Stage1] stage1_mode={args.mode}, input_channels={input_channels}")
    print(f"[Stage1] single_deg={single_deg or 'balanced-random-single'}")
    print(f"[Stage1] balanced_sampling={not args.disable_balanced_sampling}")
    print(f"[Stage1] cross_weight={CROSS_WEIGHT}, cross_interval={CROSS_INTERVAL}")
    print(f"[Stage1] device={device}, pairs={len(dataset.pairs)}, batches/epoch={len(loader)}")

    best = float("inf")
    global_step = 0
    start_epoch = 1
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.is_dir():
            resume_path = resume_path / "latest.pth"
        if not resume_path.is_file():
            raise FileNotFoundError(f"Stage-I resume checkpoint not found: {resume_path}")
        resume_ckpt = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            map_location=device,
        )
        if "optimizer" not in resume_ckpt:
            raise ValueError(f"Resume checkpoint has no optimizer state: {args.resume}")
        resume_extra = resume_ckpt.get("extra", {})
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        saved_best = resume_ckpt.get("best_metric")
        best = float(saved_best) if saved_best is not None else float("inf")
        global_step = int(resume_extra.get("global_step", 0))
        print(
            f"[Stage1] resumed_from={resume_path}, "
            f"next_epoch={start_epoch}, best_loss={best:.6f}, global_step={global_step}"
        )
        if start_epoch > args.epochs:
            raise ValueError(
                f"Checkpoint is already at epoch {start_epoch - 1}, "
                f"not below requested total epochs {args.epochs}"
            )

    for epoch in range(start_epoch, args.epochs + 1):
        # 每个 epoch 重新生成均衡退化类别 schedule。
        # 这不是“某几轮固定某退化”，而是每轮内 10 类均衡并重新打乱。
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)

        model.train()
        epoch_loss = 0.0
        epoch_cross_loss = 0.0
        cross_steps = 0
        field_stats = init_field_stats(len(deg_names))

        for step, batch in enumerate(loader, start=1):
            do_cross = (
                step % CROSS_INTERVAL == 0
                and "cross_valid" in batch
                and bool((batch["cross_valid"] > 0.5).any())
            )
            if args.mode == "single_image":
                x = batch["stage1_input"].to(device, non_blocking=True)
                modality_values = batch.get("modality", [])
                modality_dist = {m: list(modality_values).count(m) for m in sorted(set(modality_values))}
                # print(f"[Stage1][E{epoch:03d} S{step:04d}] modality_dist={modality_dist}")

                if epoch == 1 and step == 1:
                    print("[Stage1] key shapes:")
                    print(f"  stage1_input: {tuple(batch['stage1_input'].shape)}")
                    print(f"  finit_deg: {tuple(batch['finit_deg'].shape)}")
                    print(f"  deg_map: {tuple(batch['deg_map'].shape)}")
                    print(f"  deg_label: {tuple(batch['deg_label'].shape)}")
                    print(f"  valid_mask: {tuple(batch['valid_mask'].shape)}")

                if do_cross:
                    bsz = x.size(0)
                    x_pair = torch.cat([x, batch["stage1_input_b"].to(device, non_blocking=True)], dim=0)
                    pair_outputs = split_outputs(model(x_pair), bsz)
                    outputs = {key: value for key, value in pair_outputs.items() if not key.endswith("_b")}
                    outputs["cross_ab"] = model.decode_degraded(pair_outputs["F_con_b"], pair_outputs["F_deg"])
                    outputs["cross_ba"] = model.decode_degraded(pair_outputs["F_con"], pair_outputs["F_deg_b"])
                else:
                    outputs = model(x)
                loss, logs = criterion(outputs, batch)

                with torch.no_grad():
                    update_field_stats(field_stats, outputs["M"], batch["deg_map"].to(device, non_blocking=True), batch["deg_label"].to(device, non_blocking=True), batch["valid_mask"].to(device, non_blocking=True))
            else:
                x = torch.cat([batch["stage1_input"], batch["stage1_input_b"]], dim=0).to(device, non_blocking=True)
                bsz = batch["stage1_input"].size(0)

                if epoch == 1 and step == 1:
                    print("[Stage1] key shapes:")
                    print(f"  input cat: {tuple(x.shape)}")
                    print(f"  stage1_input: {tuple(batch['stage1_input'].shape)}")
                    print(f"  stage1_input_b: {tuple(batch['stage1_input_b'].shape)}")
                    print(f"  finit_deg: {tuple(batch['finit_deg'].shape)}")
                    print(f"  finit_deg_b: {tuple(batch['finit_deg_b'].shape)}")
                    print(f"  deg_map: {tuple(batch['deg_map'].shape)}")
                    print(f"  deg_map_b: {tuple(batch['deg_map_b'].shape)}")
                    print(f"  deg_label: {tuple(batch['deg_label'].shape)}")
                    print(f"  deg_label_b: {tuple(batch['deg_label_b'].shape)}")

                out_all = model(x)
                outputs = split_outputs(out_all, bsz)
                if do_cross:
                    outputs["cross_ab"] = model.decode_degraded(outputs["F_con_b"], outputs["F_deg"])
                    outputs["cross_ba"] = model.decode_degraded(outputs["F_con"], outputs["F_deg_b"])
                loss, logs = criterion(outputs, batch)

                with torch.no_grad():
                    m_stat = torch.cat([outputs["M"], outputs["M_b"]], dim=0)
                    gt_stat = torch.cat([batch["deg_map"].to(device, non_blocking=True), batch["deg_map_b"].to(device, non_blocking=True)], dim=0)
                    label_stat = torch.cat([batch["deg_label"].to(device, non_blocking=True), batch["deg_label_b"].to(device, non_blocking=True)], dim=0)
                    update_field_stats(field_stats, m_stat, gt_stat, label_stat)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            epoch_cross_loss += get_log_value(logs, "l_cross")
            if do_cross:
                cross_steps += 1
            global_step += 1

            # if step % 20 == 0:
            #     print(
            #         f"[Stage1][E{epoch:03d} S{step:04d}] "
            #         f"loss={get_log_value(logs, 'loss'):.4f} "
            #         f"decomp={get_log_value(logs, 'l_decomp'):.4f} "
            #         f"field={get_log_value(logs, 'l_field'):.4f} "
            #         f"cls={get_log_value(logs, 'l_cls'):.4f} "
            #         f"map={get_log_value(logs, 'l_map'):.4f}"
            #     )

        avg = epoch_loss / max(len(loader), 1)
        avg_cross = epoch_cross_loss / max(cross_steps, 1)
        print(
            f"[Stage1][Epoch {epoch:03d}] avg_loss={avg:.6f} "
            f"avg_cross={avg_cross:.6f} cross_steps={cross_steps}"
        )
        print_field_stats(field_stats, deg_names, prefix=f"[Stage1][Epoch {epoch:03d} FieldStats]")

        extra = {
            "deg_names": deg_names,
            "single_deg": single_deg,
            "patch_size": args.patch_size,
            "field_down": 4,
            "stage1_mode": args.mode,
            "input_channels": input_channels,
            "stage1_input_channels": input_channels,
            "stage1_input_layout": "single degraded RGB image; IR is repeated to RGB" if args.mode == "single_image" else "cat([ir_deg(1), vi_deg(3), finit_deg(3)], dim=channel)",
            "balanced_sampling": not args.disable_balanced_sampling,
            "iter_num": args.iter_num,
            "lambda_cross": CROSS_WEIGHT,
            "cross_interval": CROSS_INTERVAL,
        }

        is_best = avg < best
        if is_best:
            best = avg

        save_checkpoint(
            save_dir / "latest.pth",
            model,
            optimizer,
            epoch=epoch,
            best_metric=best,
            extra=extra,
        )

        if is_best:
            save_checkpoint(
                save_dir / "best.pth",
                model,
                optimizer,
                epoch=epoch,
                best_metric=best,
                extra=extra,
            )

        if args.vis_interval > 0 and epoch % args.vis_interval == 0:
            model.eval()
            with torch.no_grad():
                # 注意：这里 next(iter(loader)) 会重新取一个 batch。
                # 只用于观察当前 epoch 的可视化，不参与训练。
                vis_batch = next(iter(loader))
                vis_x = vis_batch["stage1_input"].to(device, non_blocking=True)
                vis_out = model(vis_x)
                save_vis(save_dir / "vis4" / f"epoch_{epoch:03d}.png", vis_out, vis_batch, deg_names)


if __name__ == "__main__":
    main()
