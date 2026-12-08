import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s1.condition import build_single_image_stage1_condition, infer_stage1_mode_from_checkpoint
from s1.data import pair_image_paths
from s1.deg import DEFAULT_DEG_NAMES, downsample_deg_map, make_recipe, synthesize_degradation
from s1.net import Stage1Net
from s2.loss import S2Loss
from s2.model import DRFusionNoJOCNet
from s2.net import S2Net
from utils.ckpt import load_checkpoint, save_checkpoint
from utils.img import align_pair, chw_tensor, gray_to_rgb, make_labeled_grid, read_gray, read_rgb
from utils.seed import set_seed


def format_seconds(seconds):
    seconds = int(max(0, seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m:d}m {s:02d}s"
    return f"{s:d}s"


def safe_filename(text):
    text = str(text)
    for ch in '<>:"/\\|?* ':
        text = text.replace(ch, "_")
    return text


def parse_focus_compounds(text, deg_names):
    items = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        combo_text, weight_text = item.split(":")
        names = tuple(name.strip() for name in combo_text.split("+") if name.strip())
        for name in names:
            if name not in deg_names:
                raise ValueError(f"focus compound 包含未知退化类别：{name}")
        items.append((names, float(weight_text)))
    total = sum(weight for _names, weight in items)
    if total <= 0:
        raise ValueError(f"focus_compound_degs 权重非法：{text}")
    return [(names, weight / total) for names, weight in items]


def sample_weighted_combo(rng, focus_items):
    p = rng.random()
    acc = 0.0
    for names, weight in focus_items:
        acc += weight
        if p <= acc:
            return names
    return focus_items[-1][0]


class CurriculumStage2Dataset(Dataset):
    def __init__(self, ir_dir, vi_dir, patch_size=128, iter_num=4512, deg_names=DEFAULT_DEG_NAMES, field_down=4, seed=2025, compound_focus_prob=0.8, focus_compound_degs="", random_compound_degs=2):
        self.ir_dir = Path(ir_dir)
        self.vi_dir = Path(vi_dir)
        self.patch_size = int(patch_size)
        self.iter_num = int(iter_num)
        self.deg_names = tuple(deg_names)
        self.field_down = int(field_down)
        self.seed = int(seed)
        self.compound_focus_prob = float(compound_focus_prob)
        self.focus_items = parse_focus_compounds(focus_compound_degs, self.deg_names)
        self.random_compound_degs = int(random_compound_degs)
        self.pairs = pair_image_paths(self.ir_dir, self.vi_dir)
        self.epoch = 0
        self.stage = "A"
        self.pair_perm = list(range(len(self.pairs)))
        self.single_schedule = None

    def __len__(self):
        return self.iter_num

    def set_epoch(self, epoch, stage):
        self.epoch = int(epoch)
        self.stage = str(stage)
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch)
        self.pair_perm = torch.randperm(len(self.pairs), generator=gen).tolist()
        if self.stage == "A":
            deg_ids = np.arange(self.iter_num, dtype=np.int64) % len(self.deg_names)
            rng = np.random.default_rng(self.seed + self.epoch * 17)
            rng.shuffle(deg_ids)
            self.single_schedule = deg_ids.tolist()
        else:
            self.single_schedule = None

    def _crop_pos(self, h, w, rng):
        ps = self.patch_size
        if h < ps or w < ps:
            raise ValueError(f"图像尺寸小于 patch_size={ps}：{h}x{w}")
        y = rng.randint(0, (h - ps) // self.field_down) * self.field_down
        x = rng.randint(0, (w - ps) // self.field_down) * self.field_down
        return y, x

    def _recipe(self, index, rng):
        if self.stage == "A":
            deg_id = int(self.single_schedule[index % len(self.single_schedule)])
            deg_name = self.deg_names[deg_id]
            return make_recipe(self.deg_names, force_names=deg_name, max_degs=1, rng=rng), "single", deg_name

        if rng.random() < self.compound_focus_prob:
            names = sample_weighted_combo(rng, self.focus_items)
            return make_recipe(self.deg_names, force_names=list(names), max_degs=len(names), rng=rng, strong_prob=0.08), "focus_compound", "+".join(names)

        n = max(2, min(int(self.random_compound_degs), len(self.deg_names)))
        names = tuple(rng.sample(list(self.deg_names), n))
        return make_recipe(self.deg_names, force_names=list(names), max_degs=n, rng=rng, strong_prob=0.08), "random_compound", "+".join(names)

    def __getitem__(self, index):
        pair_idx = self.pair_perm[index % len(self.pair_perm)]
        ir_path, vi_path = self.pairs[pair_idx]
        rng = random.Random(self.seed + self.epoch * 1000003 + int(index))
        ir = read_gray(ir_path)
        vi = read_rgb(vi_path)
        ir, vi = align_pair(ir, vi)
        recipe, compound_source, combo_name = self._recipe(index, rng)
        ir_deg, ir_label, ir_map_full, _ = synthesize_degradation(ir, self.deg_names, recipe=recipe, field_down=1, modality="ir")
        vi_deg, vi_label, vi_map_full, _ = synthesize_degradation(vi, self.deg_names, recipe=recipe, field_down=1, modality="vi")
        h, w = ir.shape
        y, x = self._crop_pos(h, w, rng)
        ps = self.patch_size
        ir_c = ir[y:y + ps, x:x + ps]
        vi_c = vi[y:y + ps, x:x + ps, :]
        ir_d = ir_deg[y:y + ps, x:x + ps]
        vi_d = vi_deg[y:y + ps, x:x + ps, :]
        label = np.maximum(ir_label, vi_label)
        map_patch = np.maximum(ir_map_full[:, y:y + ps, x:x + ps], vi_map_full[:, y:y + ps, x:x + ps])
        deg_map = downsample_deg_map(map_patch, self.field_down)
        finit_deg = 0.5 * (gray_to_rgb(ir_d) + vi_d)
        return {"ir": chw_tensor(ir_d), "vi": chw_tensor(vi_d), "ir_clean": chw_tensor(ir_c), "vi_clean": chw_tensor(vi_c), "finit_deg": chw_tensor(finit_deg), "deg_label": torch.from_numpy(label).float(), "deg_map": torch.from_numpy(deg_map).float(), "name": ir_path.name, "recipe_name": "+".join([s["name"] for s in recipe["steps"]]), "compound_source": compound_source, "focus_combo": combo_name}


def curriculum_stage(epoch):
    if epoch <= 50:
        return "A", "oracle_single", 1e-4
    if epoch <= 180:
        return "B", "oracle_compound", 5e-5
    return "C", "stage1_predicted_rehearsal", 1e-5


def load_stage1(path, deg_names, device):
    if not path:
        return None, None
    ckpt = torch.load(path, map_location="cpu")
    stage1_mode, in_channels = infer_stage1_mode_from_checkpoint(ckpt)
    if stage1_mode != "single_image" or in_channels != 3:
        raise RuntimeError(f"Stage C 需要 single-image StageI checkpoint，当前 stage1_mode={stage1_mode}, input_channels={in_channels}")
    model = Stage1Net(in_channels=in_channels, k=len(deg_names)).to(device)
    load_checkpoint(path, model=model, map_location=device)
    model.stage1_mode = stage1_mode
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"[Curriculum] loaded frozen StageI: {path}, stage1_mode={stage1_mode}, input_channels={in_channels}")
    return model, stage1_mode


def move_loss_batch(batch, device):
    return {"ir": batch["ir"].to(device, non_blocking=True), "vi": batch["vi"].to(device, non_blocking=True), "ir_clean": batch["ir_clean"].to(device, non_blocking=True), "vi_clean": batch["vi_clean"].to(device, non_blocking=True)}


def build_stage_c_m(stage1, ir, vi, target_size, print_shapes=False):
    m, m_vi_all, m_ir_all = build_single_image_stage1_condition(stage1, ir, vi, target_size=target_size, return_parts=True)
    if print_shapes:
        print(f"[Curriculum][Stage C] M_vi_all shape: {tuple(m_vi_all.shape)}")
        print(f"[Curriculum][Stage C] M_ir_all shape: {tuple(m_ir_all.shape)}")
        print(f"[Curriculum][Stage C] merged M shape: {tuple(m.shape)}")
    if m.size(1) == 20:
        raise RuntimeError(f"StageI merged M 错误地变成 20 通道：{tuple(m.shape)}")
    if m.size(1) != 10:
        raise RuntimeError(f"StageI merged M 必须是 [B,10,h,w]，当前 shape={tuple(m.shape)}")
    return m


def save_curriculum_checkpoint(path, model, optimizer, epoch, best, args, stage, stage1_mode):
    extra = {"curriculum_stage": stage, "epoch": epoch, "deg_names": tuple(DEFAULT_DEG_NAMES), "max_active": args.max_active, "step_number": args.step_number, "lambda_source": args.lambda_source, "lambda_fusion": args.lambda_fusion, "lambda_color": args.lambda_color, "lambda_ir_source": args.lambda_ir_source, "lambda_vi_source": args.lambda_vi_source, "max_ratio": 8.0, "ssim_ratio": 1.0, "ssim_vis_ratio": 1.0, "ssim_ir_ratio": 1.0, "grad_ratio": 10.0, "oracle_keep_prob": args.oracle_keep_prob, "compound_focus_prob": args.compound_focus_prob, "focus_compound_degs": args.focus_compound_degs, "random_compound_degs": args.random_compound_degs, "stage1_ckpt": args.stage1_ckpt, "stage1_mode": stage1_mode, "use_conflict": True}
    save_checkpoint(path, model, optimizer, epoch=epoch, best_metric=best, extra=extra)


def run_curriculum_vis(args, model, dataset, epoch, stage, stage_name, stage1, device, save_dir):
    vis_dir = Path(save_dir) / "vis" / f"epoch_{epoch:03d}"
    vis_dir.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            count = min(int(args.vis_samples), len(dataset))
            for idx in range(count):
                sample = dataset[idx]
                ir = sample["ir"].unsqueeze(0).to(device)
                vi = sample["vi"].unsqueeze(0).to(device)
                deg_map = sample["deg_map"].unsqueeze(0).to(device)
                deg_label = sample["deg_label"].unsqueeze(0).to(device)

                if stage == "A":
                    m, route_label, route_source = deg_map, deg_label, "oracle_single"
                elif stage == "B":
                    m, route_label, route_source = deg_map, deg_label, "oracle_compound"
                else:
                    if stage1 is None:
                        raise RuntimeError("Stage C 可视化必须提供 --stage1_ckpt，用 StageI predicted route 生成 M。")
                    m = build_stage_c_m(stage1, ir, vi, target_size=deg_map.shape[-2:], print_shapes=False)
                    route_label, route_source = None, "stage1_predicted"

                out = model(ir, vi, M=m, route_label=route_label, return_dict=True, debug_shapes=False)
                recipe_name = sample.get("recipe_name", "unknown")
                items = [
                    ("ir_clean", sample["ir_clean"]),
                    ("vi_clean", sample["vi_clean"]),
                    ("ir_deg", sample["ir"]),
                    ("vi_deg", sample["vi"]),
                    ("ir_rec", out["x_ir_rec"][0].detach().cpu().clamp(0.0, 1.0)),
                    ("vi_rec", out["x_vis_rec"][0].detach().cpu().clamp(0.0, 1.0)),
                    ("fused", out["fused_rgb"][0].detach().cpu().clamp(0.0, 1.0)),
                    ("mask", out["mask"][0].detach().cpu().clamp(0.0, 1.0)),
                ]
                filename = f"{idx:03d}_{safe_filename(stage_name)}_{safe_filename(recipe_name)}_{safe_filename(route_source)}.png"
                make_labeled_grid(items, vis_dir / filename)
        print(f"[Curriculum][vis] saved {count} samples to {vis_dir}")
    finally:
        if was_training:
            model.train()


def main():
    parser = argparse.ArgumentParser(description="StageII curriculum training: A single oracle, B compound oracle, C StageI predicted routing.")
    parser.add_argument("--ir_dir", required=True)
    parser.add_argument("--vi_dir", required=True)
    parser.add_argument("--save_dir", default="runs/s2_curriculum")
    parser.add_argument("--stage1_ckpt", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--iter_num", type=int, default=4512)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--max_active", type=int, default=3)
    parser.add_argument("--step_number", type=int, default=3)
    parser.add_argument("--lambda_source", type=float, default=5.0)
    parser.add_argument("--lambda_fusion", type=float, default=1.0)
    parser.add_argument("--lambda_color", type=float, default=12.0)
    parser.add_argument("--lambda_ir_source", type=float, default=1.0)
    parser.add_argument("--lambda_vi_source", type=float, default=1.0)
    parser.add_argument("--oracle_keep_prob", type=float, default=0.3)
    parser.add_argument("--compound_focus_prob", type=float, default=0.8)
    parser.add_argument("--focus_compound_degs", default="vi_lowlight+ir_noise:0.35,vi_rain+vi_haze:0.35,vi_lowlight+vi_noise:0.30")
    parser.add_argument("--random_compound_degs", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--vis_interval", type=int, default=10)
    parser.add_argument("--vis_samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    if args.max_active != 3:
        print(f"[Curriculum] WARNING: 课程默认使用 global top3，当前 max_active={args.max_active}")
    set_seed(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    deg_names = tuple(DEFAULT_DEG_NAMES)

    dataset = CurriculumStage2Dataset(args.ir_dir, args.vi_dir, patch_size=args.patch_size, iter_num=args.iter_num, deg_names=deg_names, seed=args.seed, compound_focus_prob=args.compound_focus_prob, focus_compound_degs=args.focus_compound_degs, random_compound_degs=args.random_compound_degs)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, drop_last=False, pin_memory=(device.type == "cuda"))
    s2net = S2Net(in_ch=7, out_ch=7, k=len(deg_names), max_active=args.max_active, use_conflict=True)
    model = DRFusionNoJOCNet(T=args.step_number, unet=s2net).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    criterion = S2Loss(lambda_source=args.lambda_source, lambda_fusion=args.lambda_fusion, lambda_color=args.lambda_color, lambda_ir_source=args.lambda_ir_source, lambda_vi_source=args.lambda_vi_source, max_ratio=8.0, ssim_ratio=1.0, ssim_vis_ratio=1.0, ssim_ir_ratio=1.0, grad_ratio=10.0).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp and device.type == "cuda"))
    stage1, stage1_mode = load_stage1(args.stage1_ckpt, deg_names, device) if args.stage1_ckpt else (None, None)

    start_epoch = 1
    best = float("inf")
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            resume_path = save_dir / args.resume
        ckpt = load_checkpoint(resume_path, model=model, optimizer=optimizer, map_location=device)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metric = ckpt.get("best_metric", best)
        best = best if best_metric is None else float(best_metric)
        print(f"[Curriculum] resumed from {resume_path}, start_epoch={start_epoch}, best={best:.6f}")

    print("[Curriculum] config")
    print(f"  device={device}, pairs={len(dataset.pairs)}, iter_num={args.iter_num}, batches/epoch={len(loader)}, batch={args.batch}")
    print(f"  stages: A 1-50 lr=1e-4, B 51-180 lr=5e-5, C 181-240 lr=1e-5")
    print(f"  S2Net mixed architecture: max_active={args.max_active}, CA=off, CNCM=on, T={args.step_number}")
    print(f"  loss: lambda_source={args.lambda_source}, lambda_fusion={args.lambda_fusion}, lambda_color={args.lambda_color}, lambda_ir_source={args.lambda_ir_source}, lambda_vi_source={args.lambda_vi_source}")
    print(f"  fusion/color ratios: max=8, ssim=1, grad=10, color lambda=12")
    print(f"  compound_focus_prob={args.compound_focus_prob}, focus_compound_degs={args.focus_compound_degs}, random_compound_degs={args.random_compound_degs}")
    print(f"  oracle_keep_prob={args.oracle_keep_prob}, stage1_ckpt={args.stage1_ckpt}, stage1_mode={stage1_mode}")

    train_start = time.time()
    epoch_times = []
    stage_c_shape_printed = False
    for epoch in range(start_epoch, args.epochs + 1):
        stage, stage_name, lr = curriculum_stage(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        dataset.set_epoch(epoch, stage)
        model.train()
        total_loss = 0.0
        class_counts = torch.zeros(len(deg_names), dtype=torch.float32)
        route_source_counts = Counter()
        selected_count_dist = Counter()
        compound_counts = Counter()
        epoch_start = time.time()

        for step, batch in enumerate(loader, start=1):
            ir = batch["ir"].to(device, non_blocking=True)
            vi = batch["vi"].to(device, non_blocking=True)
            deg_map = batch["deg_map"].to(device, non_blocking=True)
            deg_label = batch["deg_label"].to(device, non_blocking=True)
            class_counts += batch["deg_label"].float().sum(dim=0).cpu()

            if stage == "A":
                m, route_label, route_source = deg_map, deg_label, "oracle_single"
            elif stage == "B":
                m, route_label, route_source = deg_map, deg_label, "oracle_compound"
            else:
                if stage1 is None:
                    raise RuntimeError("Stage C 需要 --stage1_ckpt 指向 frozen single-image StageI。")
                if random.random() < args.oracle_keep_prob:
                    m, route_label, route_source = deg_map, deg_label, "oracle_rehearsal"
                else:
                    m = build_stage_c_m(stage1, ir, vi, target_size=deg_map.shape[-2:], print_shapes=not stage_c_shape_printed)
                    stage_c_shape_printed = True
                    route_label, route_source = None, "stage1_predicted"

            route_source_counts[route_source] += ir.size(0)
            if stage in ("B", "C"):
                for source in batch["compound_source"]:
                    compound_counts[source] += 1
                for combo in batch["focus_combo"]:
                    if combo:
                        compound_counts[combo] += 1

            sanity = step == 1 and epoch in (1, 51, 181, start_epoch)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=bool(args.amp and device.type == "cuda")):
                outputs = model(ir, vi, M=m, route_label=route_label, use_amp=bool(args.amp and device.type == "cuda"), return_dict=True, debug_shapes=sanity)
                loss, logs = criterion(outputs, move_loss_batch(batch, device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"StageII curriculum loss 非有限值：{float(loss.detach().cpu())}")

            selected = outputs.get("selected_expert_ids") or []
            for ids in selected:
                selected_count_dist[len(ids)] += 1
            if sanity:
                active = None if route_label is None else route_label.detach().float().sum(dim=1).cpu().tolist()
                expected = None if route_label is None else [torch.nonzero(row > 0, as_tuple=False).flatten().detach().cpu().tolist() for row in route_label]
                print("[Curriculum][sanity]")
                print(f"  epoch={epoch}, stage={stage_name}, route_source={route_source}")
                print(f"  M shape: {tuple(m.shape)}")
                print(f"  route_label shape: {None if route_label is None else tuple(route_label.shape)}")
                print(f"  active experts per sample: {active}")
                print(f"  selected expert ids: {selected}")
                print(f"  expected expert ids: {expected}")
                if expected is not None and selected != expected:
                    raise RuntimeError(f"oracle route selected ids 与 expected 不一致：selected={selected}, expected={expected}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())

        avg = total_loss / max(len(loader), 1)
        is_best = avg < best
        if is_best:
            best = avg
        save_curriculum_checkpoint(save_dir / "latest.pth", model, optimizer, epoch, best, args, stage, stage1_mode)
        if is_best:
            save_curriculum_checkpoint(save_dir / "best.pth", model, optimizer, epoch, best, args, stage, stage1_mode)
        if epoch == 50:
            save_curriculum_checkpoint(save_dir / "stageA_latest.pth", model, optimizer, epoch, best, args, stage, stage1_mode)
        if epoch == 180:
            save_curriculum_checkpoint(save_dir / "stageB_latest.pth", model, optimizer, epoch, best, args, stage, stage1_mode)
        if epoch == 240:
            save_curriculum_checkpoint(save_dir / "stageC_latest.pth", model, optimizer, epoch, best, args, stage, stage1_mode)

        need_vis = args.vis_interval > 0 and epoch % args.vis_interval == 0
        need_vis = need_vis or epoch in (50, 180, 240)
        if need_vis:
            run_curriculum_vis(args, model, dataset, epoch, stage, stage_name, stage1, device, save_dir)

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        elapsed = time.time() - train_start
        eta = (sum(epoch_times) / max(len(epoch_times), 1)) * max(args.epochs - epoch, 0)
        class_count_dict = {name: float(value) for name, value in zip(deg_names, class_counts.tolist())}
        print(f"[Curriculum][Epoch {epoch:03d}/{args.epochs:03d}] stage={stage_name} lr={lr:.2e} avg_loss={avg:.6f} best={best:.6f} class_counts={class_count_dict} route_source_counts={dict(route_source_counts)} selected_expert_count_dist={dict(selected_count_dist)} compound_counts={dict(compound_counts)} epoch_time={format_seconds(epoch_time)} elapsed={format_seconds(elapsed)} eta={format_seconds(eta)}")


if __name__ == "__main__":
    main()
