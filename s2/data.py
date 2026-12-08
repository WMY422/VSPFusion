# import random
# from pathlib import Path

# import numpy as np
# import torch
# from torch.utils.data import Dataset

# try:
#     from s1.data import pair_image_paths
#     from s1.deg import DEFAULT_DEG_NAMES, downsample_deg_map, make_recipe, synthesize_degradation
#     from utils.img import align_pair, chw_tensor, gray_to_rgb, read_gray, read_rgb
# except Exception:
#     import sys
#     ROOT = Path(__file__).resolve().parents[1]
#     sys.path.insert(0, str(ROOT))
#     from s1.data import pair_image_paths
#     from s1.deg import DEFAULT_DEG_NAMES, downsample_deg_map, make_recipe, synthesize_degradation
#     from utils.img import align_pair, chw_tensor, gray_to_rgb, read_gray, read_rgb


# class Stage2Dataset(Dataset):
#     def __init__(
#         self,
#         ir_dir,
#         vi_dir,
#         patch_size=128,
#         iter_num=None,
#         deg_names=DEFAULT_DEG_NAMES,
#         mode="single",
#         single_deg=None,
#         max_degs=3,
#         field_down=4,
#         balanced_sampling=True,
#         seed=2025,
#     ):
#         self.ir_dir = Path(ir_dir)
#         self.vi_dir = Path(vi_dir)
#         self.patch_size = int(patch_size)
#         self.iter_num = iter_num
#         self.deg_names = tuple(deg_names)
#         self.mode = mode
#         self.single_deg = single_deg or self.deg_names[0]
#         self.max_degs = int(max_degs)
#         self.field_down = int(field_down)
#         self.balanced_sampling = bool(balanced_sampling)
#         self.seed = int(seed)
#         self.epoch = 0
#         self.deg_schedule = None
#         self.pairs = pair_image_paths(self.ir_dir, self.vi_dir)
#         if self.mode not in ("single", "single_all", "mixed"):
#             raise ValueError(f"未知 mode={self.mode}，应为 single/single_all/mixed")
#         if self.mode == "single" and self.single_deg not in self.deg_names:
#             raise ValueError(f"single_deg={self.single_deg} 不在 deg_names={self.deg_names} 中")
#         self.set_epoch(0)

#     def __len__(self):
#         return int(self.iter_num) if self.iter_num is not None else len(self.pairs)

#     def set_epoch(self, epoch):
#         """single_all 每个 epoch 内均衡覆盖全部单退化 expert。"""
#         self.epoch = int(epoch)
#         if self.mode != "single_all" or not self.balanced_sampling:
#             self.deg_schedule = None
#             return
#         n = len(self)
#         k = len(self.deg_names)
#         deg_ids = np.arange(n, dtype=np.int64) % k
#         rng = np.random.default_rng(self.seed + self.epoch)
#         rng.shuffle(deg_ids)
#         self.deg_schedule = deg_ids.tolist()

#     def _select_deg_name(self, index):
#         if self.mode == "single":
#             return self.single_deg
#         if self.mode == "single_all":
#             if self.deg_schedule is not None:
#                 return self.deg_names[int(self.deg_schedule[index % len(self.deg_schedule)])]
#             return random.choice(self.deg_names)
#         return None

#     def _crop_pos(self, h, w):
#         ps = self.patch_size
#         if h < ps or w < ps:
#             raise ValueError(f"图像尺寸小于 patch_size={ps}：{h}x{w}")
#         y = random.randint(0, (h - ps) // self.field_down) * self.field_down
#         x = random.randint(0, (w - ps) // self.field_down) * self.field_down
#         return y, x

#     def _recipe(self, index):
#         if self.mode in ("single", "single_all"):
#             deg_name = self._select_deg_name(index)
#             return make_recipe(self.deg_names, force_names=deg_name, max_degs=1), deg_name
#         if self.mode == "mixed":
#             return make_recipe(self.deg_names, force_names=None, max_degs=self.max_degs, strong_prob=0.08), None
#         raise ValueError(f"未知 mode={self.mode}，应为 single/single_all/mixed")

#     def __getitem__(self, index):
#         ir_path, vi_path = self.pairs[index % len(self.pairs)]
#         ir = read_gray(ir_path)
#         vi = read_rgb(vi_path)
#         ir, vi = align_pair(ir, vi)
#         recipe, deg_name = self._recipe(index)

#         ir_deg, ir_label, ir_map_full, _ = synthesize_degradation(ir, self.deg_names, recipe=recipe, field_down=1, modality="ir")
#         vi_deg, vi_label, vi_map_full, _ = synthesize_degradation(vi, self.deg_names, recipe=recipe, field_down=1, modality="vi")
#         h, w = ir.shape
#         y, x = self._crop_pos(h, w)
#         ps = self.patch_size

#         ir_c = ir[y:y + ps, x:x + ps]
#         vi_c = vi[y:y + ps, x:x + ps, :]
#         ir_d = ir_deg[y:y + ps, x:x + ps]
#         vi_d = vi_deg[y:y + ps, x:x + ps, :]
#         map_patch_np = np.maximum(ir_map_full[:, y:y + ps, x:x + ps], vi_map_full[:, y:y + ps, x:x + ps])
#         map_patch = torch.from_numpy(downsample_deg_map(map_patch_np, self.field_down)).float()
#         label = np.maximum(ir_label, vi_label)
#         if deg_name is None:
#             deg_index = int(label.argmax()) if float(label.max()) > 0.0 else -1
#         else:
#             deg_index = int(self.deg_names.index(deg_name))

#         # Stage2 joint state 是 IR(1)+VIS RGB(3)+fused RGB(3)。
#         finit_deg = 0.5 * (gray_to_rgb(ir_d) + vi_d)
#         return {
#             "ir": chw_tensor(ir_d),
#             "vi": chw_tensor(vi_d),
#             "ir_clean": chw_tensor(ir_c),
#             "vi_clean": chw_tensor(vi_c),
#             "finit_deg": chw_tensor(finit_deg),
#             "deg_label": torch.from_numpy(label).float(),
#             "deg_map": map_patch,
#             "deg_index": torch.tensor(deg_index, dtype=torch.long),
#             "name": ir_path.name,
#             "recipe_name": "+".join([s["name"] for s in recipe["steps"]]),
#         }


# def load_pair_as_tensors(ir_path, vi_path):
#     ir = read_gray(ir_path)
#     vi = read_rgb(vi_path)
#     ir, vi = align_pair(ir, vi)
#     return chw_tensor(ir), chw_tensor(vi)
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from s1.data import pair_image_paths
    from s1.deg import DEFAULT_DEG_NAMES, downsample_deg_map, make_recipe, synthesize_degradation
    from utils.img import align_pair, chw_tensor, gray_to_rgb, read_gray, read_rgb
except Exception:
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from s1.data import pair_image_paths
    from s1.deg import DEFAULT_DEG_NAMES, downsample_deg_map, make_recipe, synthesize_degradation
    from utils.img import align_pair, chw_tensor, gray_to_rgb, read_gray, read_rgb

VI_DEG_NAMES = ("vi_noise", "vi_rain", "vi_haze", "vi_lowlight", "vi_blur", "vi_overlight", "vi_snow")
IR_DEG_NAMES = ("ir_noise", "ir_stripnoise", "ir_lowcontrast")


def _sample_two_deg_names(rng, deg_names, vi_only_prob=0.5, vi_ir_prob=0.4):
    vi_names = [d for d in VI_DEG_NAMES if d in deg_names]
    ir_names = [d for d in IR_DEG_NAMES if d in deg_names]
    if len(vi_names) < 2 or len(ir_names) < 2:
        raise ValueError(f"mixed 2-deg 需要至少 2 个 VIS 退化和 2 个 IR 退化，当前 deg_names={deg_names}")

    p = rng.random()

    if p < vi_only_prob:
        return rng.sample(vi_names, 2)

    if p < vi_only_prob + vi_ir_prob:
        return [rng.choice(vi_names), rng.choice(ir_names)]

    return rng.sample(ir_names, 2)

class Stage2Dataset(Dataset):
    def __init__(
        self,
        ir_dir,
        vi_dir,
        patch_size=128,
        iter_num=None,
        deg_names=DEFAULT_DEG_NAMES,
        mode="single",
        single_deg=None,
        max_degs=3,
        field_down=4,
        balanced_sampling=True,
        seed=2025,
    ):
        self.ir_dir = Path(ir_dir)
        self.vi_dir = Path(vi_dir)
        self.patch_size = int(patch_size)
        self.iter_num = iter_num
        self.deg_names = tuple(deg_names)
        self.mode = mode
        self.single_deg = single_deg or self.deg_names[0]
        self.max_degs = int(max_degs)
        self.field_down = int(field_down)
        self.balanced_sampling = bool(balanced_sampling)
        self.seed = int(seed)
        self.epoch = 0
        self.deg_schedule = None
        self.pairs = pair_image_paths(self.ir_dir, self.vi_dir)
        if self.mode not in ("single", "single_all", "mixed"):
            raise ValueError(f"未知 mode={self.mode}，应为 single/single_all/mixed")
        if self.mode == "mixed" and self.max_degs < 2:
            raise ValueError("mode='mixed' 时 max_degs 必须 >= 2。mixed oracle 2-deg 请设置 --max_active 2。")
        if self.mode == "single" and self.single_deg not in self.deg_names:
            raise ValueError(f"single_deg={self.single_deg} 不在 deg_names={self.deg_names} 中")
        self.set_epoch(0)

    def __len__(self):
        return int(self.iter_num) if self.iter_num is not None else len(self.pairs)

    def set_epoch(self, epoch):
        """single_all 每个 epoch 内均衡覆盖全部单退化 expert。"""
        self.epoch = int(epoch)
        if self.mode != "single_all" or not self.balanced_sampling:
            self.deg_schedule = None
            return
        n = len(self)
        k = len(self.deg_names)
        deg_ids = np.arange(n, dtype=np.int64) % k
        rng = np.random.default_rng(self.seed + self.epoch)
        rng.shuffle(deg_ids)
        self.deg_schedule = deg_ids.tolist()

    def _select_deg_name(self, index):
        if self.mode == "single":
            return self.single_deg
        if self.mode == "single_all":
            if self.deg_schedule is not None:
                return self.deg_names[int(self.deg_schedule[index % len(self.deg_schedule)])]
            return random.choice(self.deg_names)
        return None

    def _crop_pos(self, h, w):
        ps = self.patch_size
        if h < ps or w < ps:
            raise ValueError(f"图像尺寸小于 patch_size={ps}：{h}x{w}")
        y = random.randint(0, (h - ps) // self.field_down) * self.field_down
        x = random.randint(0, (w - ps) // self.field_down) * self.field_down
        return y, x

    def _recipe(self, index):
        if self.mode in ("single", "single_all"):
            deg_name = self._select_deg_name(index)
            return make_recipe(self.deg_names, force_names=deg_name, max_degs=1), deg_name
        if self.mode == "mixed":
            # mixed oracle A 阶段严格生成 2 个退化：
            # 50% VIS+VIS，40% VIS+IR，10% IR+IR；不再随机生成 1 个或 3 个。
            rng = random.Random(self.seed + self.epoch * 1000003 + int(index))
            deg_names = _sample_two_deg_names(rng, self.deg_names)
            return make_recipe(self.deg_names, force_names=deg_names, max_degs=2, rng=rng, strong_prob=0.08), None
        raise ValueError(f"未知 mode={self.mode}，应为 single/single_all/mixed")

    def __getitem__(self, index):
        ir_path, vi_path = self.pairs[index % len(self.pairs)]
        ir = read_gray(ir_path)
        vi = read_rgb(vi_path)
        ir, vi = align_pair(ir, vi)
        recipe, deg_name = self._recipe(index)

        ir_deg, ir_label, ir_map_full, _ = synthesize_degradation(ir, self.deg_names, recipe=recipe, field_down=1, modality="ir")
        vi_deg, vi_label, vi_map_full, _ = synthesize_degradation(vi, self.deg_names, recipe=recipe, field_down=1, modality="vi")
        h, w = ir.shape
        y, x = self._crop_pos(h, w)
        ps = self.patch_size

        ir_c = ir[y:y + ps, x:x + ps]
        vi_c = vi[y:y + ps, x:x + ps, :]
        ir_d = ir_deg[y:y + ps, x:x + ps]
        vi_d = vi_deg[y:y + ps, x:x + ps, :]
        map_patch_np = np.maximum(ir_map_full[:, y:y + ps, x:x + ps], vi_map_full[:, y:y + ps, x:x + ps])
        map_patch = torch.from_numpy(downsample_deg_map(map_patch_np, self.field_down)).float()
        label = np.maximum(ir_label, vi_label)
        if deg_name is None:
            deg_index = -1
        else:
            deg_index = int(self.deg_names.index(deg_name))

        # Stage2 joint state 是 IR(1)+VIS RGB(3)+fused RGB(3)。
        finit_deg = 0.5 * (gray_to_rgb(ir_d) + vi_d)
        return {
            "ir": chw_tensor(ir_d),
            "vi": chw_tensor(vi_d),
            "ir_clean": chw_tensor(ir_c),
            "vi_clean": chw_tensor(vi_c),
            "finit_deg": chw_tensor(finit_deg),
            "deg_label": torch.from_numpy(label).float(),
            "deg_map": map_patch,
            "deg_index": torch.tensor(deg_index, dtype=torch.long),
            "name": ir_path.name,
            "recipe_name": "+".join([s["name"] for s in recipe["steps"]]),
        }


def load_pair_as_tensors(ir_path, vi_path):
    ir = read_gray(ir_path)
    vi = read_rgb(vi_path)
    ir, vi = align_pair(ir, vi)
    return chw_tensor(ir), chw_tensor(vi)
