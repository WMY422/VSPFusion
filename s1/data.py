import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .deg import DEFAULT_DEG_NAMES, downsample_deg_map, make_recipe, synthesize_degradation
except Exception:
    from deg import DEFAULT_DEG_NAMES, downsample_deg_map, make_recipe, synthesize_degradation

try:
    from utils.img import align_pair, chw_tensor, gray_to_rgb, list_images, read_gray, read_rgb
except Exception:
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from utils.img import align_pair, chw_tensor, gray_to_rgb, list_images, read_gray, read_rgb


def pair_image_paths(ir_dir, vi_dir):
    ir_files = list_images(ir_dir)
    vi_files = list_images(vi_dir)
    vi_by_name = {p.name: p for p in vi_files}
    vi_by_stem = {p.stem: p for p in vi_files}
    pairs = []
    for ir in ir_files:
        vi = vi_by_name.get(ir.name) or vi_by_stem.get(ir.stem)
        if vi is not None:
            pairs.append((ir, vi))
    if not pairs:
        n = min(len(ir_files), len(vi_files))
        if n == 0:
            raise FileNotFoundError(f"未找到成对图像：IR={ir_dir}, VIS={vi_dir}")
        pairs = list(zip(ir_files[:n], vi_files[:n]))
        print("[Stage1Dataset] 未找到同名 IR/VIS 文件，暂按排序配对。请确认数据是一一对应的。")
    return pairs

VI_DEG_NAMES = ("vi_noise", "vi_rain", "vi_haze", "vi_lowlight", "vi_blur", "vi_overlight", "vi_snow")
IR_DEG_NAMES = ("ir_noise", "ir_stripnoise", "ir_lowcontrast")
class Stage1Dataset(Dataset):
    def __init__(
        self,
        ir_dir,
        vi_dir,
        patch_size=128,
        iter_num=None,
        deg_names=DEFAULT_DEG_NAMES,
        single_deg=None,
        return_sources=False,
        field_down=4,
        balanced_sampling=True,
        seed=2025,
    ):
        self.ir_dir = Path(ir_dir)
        self.vi_dir = Path(vi_dir)
        self.patch_size = int(patch_size)
        self.iter_num = iter_num
        self.deg_names = tuple(deg_names)
        self.single_deg = single_deg
        self.return_sources = return_sources
        self.field_down = int(field_down)
        self.balanced_sampling = bool(balanced_sampling)
        self.seed = int(seed)
        self.epoch = 0

        self.pairs = pair_image_paths(self.ir_dir, self.vi_dir)
        if len(self.pairs) < 2:
            raise RuntimeError("Stage1Dataset 至少需要 2 对图像，才能构造同 recipe 的交叉样本。")
        if self.single_deg is not None and self.single_deg not in self.deg_names:
            raise ValueError(f"single_deg={self.single_deg} 不在 deg_names={self.deg_names} 中")

        self.deg_schedule = None
        self.set_epoch(0)
    def __len__(self):
        return int(self.iter_num) if self.iter_num is not None else len(self.pairs)

    def set_epoch(self, epoch):
        """
        每个 epoch 重新生成一个退化类别 schedule。

        目的：
        1. 保证 10 类退化在一个 epoch 内近似均衡出现；
        2. 避免“某张图永远对应某种退化”的捷径；
        3. 退化类别均衡，但退化强度、patch、图像内容仍然随机。
        """
        self.epoch = int(epoch)

        if self.single_deg is not None:
            self.deg_schedule = None
            return

        if not self.balanced_sampling:
            self.deg_schedule = None
            return

        n = len(self)
        k = len(self.deg_names)

        # 生成 0,1,...,K-1 重复序列，保证每类数量接近一致。
        deg_ids = np.arange(n, dtype=np.int64) % k

        # 每个 epoch 重新 shuffle，避免固定 index 对应固定退化。
        rng = np.random.default_rng(self.seed + self.epoch)
        rng.shuffle(deg_ids)

        self.deg_schedule = deg_ids.tolist()

    def _select_deg_name(self, index):
        """
        返回当前样本使用的退化类别名。
        single_deg 优先；否则使用 balanced schedule；最后退回随机采样。
        """
        if self.single_deg is not None:
            return self.single_deg

        if self.deg_schedule is not None:
            deg_id = int(self.deg_schedule[index % len(self.deg_schedule)])
            return self.deg_names[deg_id]

        return random.choice(self.deg_names)
    def _load_pair(self, idx):
        ir_path, vi_path = self.pairs[idx % len(self.pairs)]
        ir = read_gray(ir_path)
        vi = read_rgb(vi_path)
        ir, vi = align_pair(ir, vi)
        return ir, vi, ir_path.name

    def _crop_pos(self, h, w):
        ps = self.patch_size
        if h < ps or w < ps:
            raise ValueError(f"图像尺寸小于 patch_size={ps}：{h}x{w}")
        max_y = (h - ps) // self.field_down
        max_x = (w - ps) // self.field_down
        y = random.randint(0, max_y) * self.field_down
        x = random.randint(0, max_x) * self.field_down
        return y, x

    def _make_one(self, idx, recipe):
        ir, vi, name = self._load_pair(idx)
        ir_deg, ir_label, ir_map_full, _ = synthesize_degradation(ir, self.deg_names, recipe=recipe, field_down=1, modality="ir")
        vi_deg, vi_label, vi_map_full, _ = synthesize_degradation(vi, self.deg_names, recipe=recipe, field_down=1, modality="vi")
        h, w = ir.shape
        y, x = self._crop_pos(h, w)
        ps = self.patch_size

        ir_c = ir[y:y + ps, x:x + ps]
        vi_c = vi[y:y + ps, x:x + ps, :]
        ir_d = ir_deg[y:y + ps, x:x + ps]
        vi_d = vi_deg[y:y + ps, x:x + ps, :]

        # 退化作用场 M 是 K 个弱监督空间图。vi_* 只在 VIS map 有响应，ir_* 只在 IR map 有响应。
        label = np.maximum(ir_label, vi_label)
        map_patch = np.maximum(ir_map_full[:, y:y + ps, x:x + ps], vi_map_full[:, y:y + ps, x:x + ps])
        deg_map = downsample_deg_map(map_patch, self.field_down)

        ir_rgb = gray_to_rgb(ir_c)
        ir_deg_rgb = gray_to_rgb(ir_d)
        finit_clean = 0.5 * (ir_rgb + vi_c)
        finit_deg = 0.5 * (ir_deg_rgb + vi_d)
        # Stage1 现在显式输入 7 通道：[IR_deg(1), VIS_deg(3), Finit_deg(3)]。
        # 保留 finit_deg/finit_clean 给原有分解 loss 和可视化使用，避免改动训练目标。
        stage1_input = np.concatenate([ir_d[..., None], vi_d, finit_deg], axis=2)

        out = {
            "stage1_input": chw_tensor(stage1_input),
            "finit_deg": chw_tensor(finit_deg),
            "finit_clean": chw_tensor(finit_clean),
            "deg_label": torch.from_numpy(label).float(),
            "deg_map": torch.from_numpy(deg_map).float(),
            "name": name,
        }
        if self.return_sources:
            out.update({
                "ir_clean": chw_tensor(ir_c),
                "vi_clean": chw_tensor(vi_c),
                "ir_deg": chw_tensor(ir_d),
                "vi_deg": chw_tensor(vi_d),
            })
        return out

    def __getitem__(self, index):
        idx_a = index % len(self.pairs)
        idx_b = random.randrange(len(self.pairs) - 1)
        if idx_b >= idx_a:
            idx_b += 1

        deg_name = self._select_deg_name(index)
        recipe = make_recipe(deg_names=self.deg_names, force_names=deg_name, max_degs=1)

        a = self._make_one(idx_a, recipe)
        b = self._make_one(idx_b, recipe)

        sample = dict(a)
        for key, value in b.items():
            if isinstance(value, torch.Tensor):
                sample[f"{key}_b"] = value

        sample["cross_valid"] = torch.tensor(float(recipe.get("cross_valid", 0.0)), dtype=torch.float32)
        sample["deg_index"] = torch.tensor(int(self.deg_names.index(deg_name)), dtype=torch.long)
        sample["recipe_name"] = "+".join([s["name"] for s in recipe["steps"]])

        return sample

class Stage1SingleImageDataset(Dataset):
    """单图像 StageI 数据集：VIS/IR 各自输入一张退化图，输出同一 10 类 M。"""

    def __init__(self, ir_dir, vi_dir, patch_size=128, iter_num=None, deg_names=DEFAULT_DEG_NAMES, single_deg=None, field_down=4, balanced_sampling=True, seed=2025, cross_pairs=False):
        self.ir_dir = Path(ir_dir)
        self.vi_dir = Path(vi_dir)
        self.patch_size = int(patch_size)
        self.iter_num = iter_num
        self.deg_names = tuple(deg_names)
        self.single_deg = single_deg
        self.field_down = int(field_down)
        self.balanced_sampling = bool(balanced_sampling)
        self.seed = int(seed)
        self.cross_pairs = bool(cross_pairs)
        self.epoch = 0
        self.pairs = pair_image_paths(self.ir_dir, self.vi_dir)
        if self.cross_pairs and len(self.pairs) < 2:
            raise ValueError("cross reconstruction requires at least two distinct IR/VIS scene pairs")
        self.vi_names = [name for name in VI_DEG_NAMES if name in self.deg_names]
        self.ir_names = [name for name in IR_DEG_NAMES if name in self.deg_names]
        if not self.vi_names or not self.ir_names:
            raise ValueError(f"single_image StageI 需要 vi_* 和 ir_* 退化类别，当前 deg_names={self.deg_names}")
        if self.single_deg is not None and self.single_deg not in self.deg_names:
            raise ValueError(f"single_deg={self.single_deg} 不在 deg_names={self.deg_names} 中")
        self.deg_schedule = None
        self.set_epoch(0)

    def __len__(self):
        return int(self.iter_num) if self.iter_num is not None else len(self.pairs) * 2

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        if self.single_deg is not None or not self.balanced_sampling:
            self.deg_schedule = None
            return
        n = len(self)
        k = len(self.deg_names)
        deg_ids = np.arange(n, dtype=np.int64) % k
        rng = np.random.default_rng(self.seed + self.epoch)
        rng.shuffle(deg_ids)
        self.deg_schedule = deg_ids.tolist()

    def _select_deg_name(self, index):
        if self.single_deg is not None:
            return self.single_deg
        if self.deg_schedule is not None:
            return self.deg_names[int(self.deg_schedule[index % len(self.deg_schedule)])]
        if random.random() < 0.7:
            return random.choice(self.vi_names)
        return random.choice(self.ir_names)

    def _crop_pos(self, h, w):
        ps = self.patch_size
        if h < ps or w < ps:
            raise ValueError(f"图像尺寸小于 patch_size={ps}：{h}x{w}")
        y = random.randint(0, (h - ps) // self.field_down) * self.field_down
        x = random.randint(0, (w - ps) // self.field_down) * self.field_down
        return y, x

    def _make_single(self, index, deg_name, recipe):
        ir_path, vi_path = self.pairs[index % len(self.pairs)]
        ir = read_gray(ir_path)
        vi = read_rgb(vi_path)
        ir, vi = align_pair(ir, vi)
        modality = "vi" if deg_name.startswith("vi_") else "ir"
        h, w = ir.shape
        y, x = self._crop_pos(h, w)
        ps = self.patch_size
        valid_mask = np.zeros((len(self.deg_names),), dtype=np.float32)

        if modality == "vi":
            vi_deg, label, map_full, _ = synthesize_degradation(vi, self.deg_names, recipe=recipe, field_down=1, modality="vi")
            clean = vi[y:y + ps, x:x + ps, :]
            deg = vi_deg[y:y + ps, x:x + ps, :]
            valid_mask[:7] = 1.0
        else:
            ir_deg, label, map_full, _ = synthesize_degradation(ir, self.deg_names, recipe=recipe, field_down=1, modality="ir")
            clean = gray_to_rgb(ir[y:y + ps, x:x + ps])
            deg = gray_to_rgb(ir_deg[y:y + ps, x:x + ps])
            valid_mask[7:10] = 1.0

        map_patch = map_full[:, y:y + ps, x:x + ps]
        deg_map = downsample_deg_map(map_patch, self.field_down)
        return {
            "stage1_input": chw_tensor(deg),
            "x": chw_tensor(deg),
            "finit_deg": chw_tensor(deg),
            "finit_clean": chw_tensor(clean),
            "deg_label": torch.from_numpy(label).float(),
            "deg_map": torch.from_numpy(deg_map).float(),
            "valid_mask": torch.from_numpy(valid_mask).float(),
            "modality": modality,
            "deg_index": torch.tensor(int(self.deg_names.index(deg_name)), dtype=torch.long),
            "name": ir_path.name if modality == "ir" else vi_path.name,
            "recipe_name": "+".join([s["name"] for s in recipe["steps"]]),
        }

    def __getitem__(self, index):
        deg_name = self._select_deg_name(index)
        recipe = make_recipe(deg_names=self.deg_names, force_names=deg_name, max_degs=1)
        sample = self._make_single(index, deg_name, recipe)
        if not self.cross_pairs:
            return sample

        idx_a = index % len(self.pairs)
        idx_b = (idx_a + 1) % len(self.pairs)
        sample_b = self._make_single(idx_b, deg_name, recipe)
        for key, value in sample_b.items():
            if isinstance(value, torch.Tensor):
                sample[f"{key}_b"] = value
        sample["cross_valid"] = torch.tensor(float(recipe.get("cross_valid", 0.0)), dtype=torch.float32)
        return sample
