from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"图像目录不存在：{folder}")
    files = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not files:
        raise FileNotFoundError(f"目录中没有图像文件：{folder}")
    return files


def read_gray(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float32) / 255.0


def read_rgb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def align_pair(ir, vi):
    h = min(ir.shape[0], vi.shape[0])
    w = min(ir.shape[1], vi.shape[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"IR/VIS 尺寸非法：IR={ir.shape}, VIS={vi.shape}")
    return ir[:h, :w], vi[:h, :w, :]


def gray_to_rgb(x):
    if x.ndim == 2:
        return np.repeat(x[..., None], 3, axis=2)
    if x.ndim == 3 and x.shape[2] == 1:
        return np.repeat(x, 3, axis=2)
    return x


def chw_tensor(img):
    if img.ndim == 2:
        img = img[..., None]
    img = np.ascontiguousarray(img.transpose(2, 0, 1))
    return torch.from_numpy(img).float().clamp(0.0, 1.0)


def tensor_to_numpy_img(x):
    if x.dim() == 4:
        x = x[0]
    x = x.detach().float().cpu().clamp(0.0, 1.0)
    if x.size(0) == 1:
        arr = x[0].numpy()
        arr = np.repeat(arr[..., None], 3, axis=2)
    else:
        arr = x[:3].permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def save_tensor_image(x, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(tensor_to_numpy_img(x)).save(path)


def heatmap_tensor(x):
    if x.dim() == 4:
        x = x[0]
    if x.dim() == 3:
        x = x[0]
    x = x.detach().float().cpu()
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    arr = (x.numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def make_labeled_grid(items, path, cell_size=160):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cells = []
    for name, value in items:
        if isinstance(value, torch.Tensor):
            img = Image.fromarray(tensor_to_numpy_img(value))
        elif isinstance(value, Image.Image):
            img = value.convert("RGB")
        else:
            raise TypeError(f"不支持的可视化类型：{type(value)}")
        img = img.resize((cell_size, cell_size), Image.BILINEAR)
        canvas = Image.new("RGB", (cell_size, cell_size + 22), (255, 255, 255))
        canvas.paste(img, (0, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 4), str(name), fill=(0, 0, 0))
        cells.append(canvas)
    grid = Image.new("RGB", (cell_size * len(cells), cell_size + 22), (255, 255, 255))
    for i, cell in enumerate(cells):
        grid.paste(cell, (i * cell_size, 0))
    grid.save(path)


def pad_to_multiple(x, multiple=4):
    h, w = x.shape[-2:]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph == 0 and pw == 0:
        return x, (h, w)
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), (h, w)

