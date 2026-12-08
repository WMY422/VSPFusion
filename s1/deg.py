import random
from copy import deepcopy

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import cv2
except Exception:
    cv2 = None


DEFAULT_DEG_NAMES = (
    "vi_noise", "vi_rain", "vi_haze", "vi_lowlight", "vi_blur", "vi_overlight", "vi_snow",
    "ir_noise", "ir_stripnoise", "ir_lowcontrast",
)
SUPPORTED_DEG_NAMES = DEFAULT_DEG_NAMES
NOISE_LIKE_DEG_NAMES = {"vi_noise", "vi_rain", "vi_snow", "ir_noise", "ir_stripnoise"}


def _as_float(img):
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _resize_map(x, out_h, out_w):
    x = np.asarray(x, dtype=np.float32)
    if x.shape == (out_h, out_w):
        return x
    im = Image.fromarray(np.clip(x * 255.0, 0, 255).astype(np.uint8)).convert("L")
    im = im.resize((out_w, out_h), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def downsample_deg_map(deg_map, field_down=4):
    """把全分辨率退化作用场 M 下采样到网络监督尺度，例如 128 -> 32。"""
    if field_down <= 1:
        return deg_map.astype(np.float32)
    k, h, w = deg_map.shape
    out_h = max(1, h // field_down)
    out_w = max(1, w // field_down)
    out = np.zeros((k, out_h, out_w), dtype=np.float32)
    for i in range(k):
        out[i] = _resize_map(deg_map[i], out_h, out_w)
    return out


def _deg_modality(name):
    if name.startswith("vi_"):
        return "vi"
    if name.startswith("ir_"):
        return "ir"
    raise ValueError(f"退化类别必须带 vi_/ir_ 前缀，当前 name={name}")


def _rng_from_step(step):
    return np.random.RandomState(int(step["seed"]))


def _pil_from_float(img):
    arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    mode = "L" if img.ndim == 2 else "RGB"
    return Image.fromarray(arr, mode=mode)


def _float_from_pil(pil, is_gray):
    arr = np.asarray(pil.convert("L" if is_gray else "RGB"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def _smooth_random_field(h, w, rng, small=16, blur=5.0):
    sh = max(2, h // max(2, small))
    sw = max(2, w // max(2, small))
    base = rng.rand(sh, sw).astype(np.float32)
    im = Image.fromarray((base * 255.0).astype(np.uint8)).convert("L")
    im = im.resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius=blur))
    field = np.asarray(im, dtype=np.float32) / 255.0
    return np.clip(field, 0.0, 1.0)


def _rng_randint(rng, low, high):
    """返回 [low, high) 的整数，兼容 random.Random 和 numpy RNG。"""
    if hasattr(rng, "integers"):
        return int(rng.integers(low, high))
    if hasattr(rng, "randrange"):
        return int(rng.randrange(low, high))
    return int(rng.randint(low, high - 1))



def _box_blur(x, ksize=22):
    """近似 cv2.blur(x, (ksize, ksize))，优先使用 cv2。"""
    x = np.asarray(x, dtype=np.float32)

    if cv2 is not None:
        return cv2.blur(x, (int(ksize), int(ksize))).astype(np.float32)

    # cv2 不可用时使用 PIL 近似。
    # PIL BoxBlur 的 radius 不是 kernel size，因此这里只作为 fallback。
    im = Image.fromarray(np.clip(x * 255.0, 0, 255).astype(np.uint8)).convert("L")
    im = im.filter(ImageFilter.BoxBlur(radius=max(1, int(ksize) // 2)))
    return (np.asarray(im, dtype=np.float32) / 255.0).astype(np.float32)


def _as_3d_mask(mask, img):
    """把 [H,W] mask 扩展到 RGB 图像可广播形状。"""
    mask = np.asarray(mask, dtype=np.float32)
    if img.ndim == 2:
        return mask
    if img.ndim == 3:
        return mask[..., None]
    raise ValueError(f"img 只支持 2D/3D，当前 shape={img.shape}")


def _pseudo_depth_for_haze(img):
    """
    无真实 depth map 时的确定性伪深度先验。

    目的：
    1. 避免随机 smooth field 造成块状/斑状假雾；
    2. 让图像上方/远处更容易起雾，下方/近处雾更弱；
    3. 用亮度弱辅助：亮区域更可能接近天空/远景，雾略强。

    注意：
    A pseudo-depth field is estimated when a measured depth map is unavailable.
    """
    img = _as_float(img)
    h, w = img.shape[:2]

    # vertical: 上方为 0，下方为 1。
    # Smaller pseudo-depth values produce stronger haze.
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    vertical_depth = np.repeat(y, w, axis=1)

    if img.ndim == 3:
        gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    else:
        gray = img

    gray = _box_blur(gray.astype(np.float32), ksize=31)
    gray = np.clip(gray, 0.0, 1.0)

    # 亮区域通常更可能是天空/远处，令其 depth 稍低，从而雾稍强。
    brightness_depth = 1.0 - gray

    # 主体仍然使用垂直先验，避免亮度造成过强局部伪影。
    pseudo_depth = 0.80 * vertical_depth + 0.20 * brightness_depth
    pseudo_depth = _box_blur(pseudo_depth, ksize=22)

    return np.clip(pseudo_depth, 0.0, 1.0).astype(np.float32)


def _filter2d_reflect(img, kernel):
    kernel = np.asarray(kernel, dtype=np.float32)
    if cv2 is not None:
        return cv2.filter2D(img.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REFLECT)

    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    if img.ndim == 2:
        padded = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
        out = np.zeros_like(img, dtype=np.float32)
    else:
        padded = np.pad(img, ((ph, ph), (pw, pw), (0, 0)), mode="reflect")
        out = np.zeros_like(img, dtype=np.float32)
    h, w = img.shape[:2]
    for yy in range(kh):
        for xx in range(kw):
            weight = float(kernel[yy, xx])
            if abs(weight) < 1e-12:
                continue
            out += weight * padded[yy:yy + h, xx:xx + w]
    return out


def _motion_blur_kernel(length, angle):
    length = max(1, int(length))
    if length % 2 == 0:
        length += 1
    center = length // 2
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[center, :] = 1.0
    if cv2 is not None:
        mat = cv2.getRotationMatrix2D((center, center), float(angle), 1.0)
        kernel = cv2.warpAffine(kernel, mat, (length, length))
    else:
        im = Image.fromarray(np.clip(kernel * 255.0, 0, 255).astype(np.uint8)).convert("L")
        im = im.rotate(float(angle), resample=Image.BILINEAR)
        kernel = np.asarray(im, dtype=np.float32) / 255.0
    kernel_sum = float(kernel.sum())
    if kernel_sum <= 1e-8:
        kernel[center, center] = 1.0
        kernel_sum = 1.0
    return kernel / kernel_sum



def _rain_noise(h, w, value, rng):
    noise = rng.uniform(0, 256, size=(h, w)).astype(np.float32)
    v = float(value) * 0.01
    noise[noise < (256.0 - v)] = 0.0
    kernel = np.array([[0, 0.1, 0], [0.1, 8, 0.1], [0, 0.1, 0]], dtype=np.float32)
    return _filter2d_reflect(noise, kernel)


def _rain_blur(noise, length=30, angle=-30, w=3):
    length = int(length)
    if cv2 is not None:
        trans = cv2.getRotationMatrix2D((length / 2, length / 2), float(angle) - 45.0, 1.0 - length / 100.0)
        diag = np.diag(np.ones(length, dtype=np.float32))
        kernel = cv2.warpAffine(diag, trans, (length, length))
        kernel = cv2.GaussianBlur(kernel, (int(w), int(w)), 0)
        blurred = cv2.filter2D(noise.astype(np.float32), -1, kernel)
    else:
        kernel = np.diag(np.ones(length, dtype=np.float32))
        im = Image.fromarray(np.clip(kernel * 255.0, 0, 255).astype(np.uint8)).convert("L")
        im = im.rotate(float(angle) - 45.0, resample=Image.BILINEAR)
        im = im.filter(ImageFilter.GaussianBlur(radius=max(1, int(w) // 2)))
        kernel = np.asarray(im, dtype=np.float32) / 255.0
        blurred = _filter2d_reflect(noise.astype(np.float32), kernel)
    mn, mx = float(blurred.min()), float(blurred.max())
    if mx > mn:
        blurred = (blurred - mn) / (mx - mn) * 255.0
    else:
        blurred = np.zeros_like(blurred, dtype=np.float32)
    return np.clip(blurred, 0, 255).astype(np.float32)


def make_recipe(deg_names=DEFAULT_DEG_NAMES, force_names=None, max_degs=1, rng=None, strong_prob=0.15):
    """生成可 replay 的退化 recipe。

    Stage I 当前默认单退化训练：每个样本只随机选择一个带模态前缀的类别。
    """
    rng = rng or random
    deg_names = tuple(deg_names)
    for name in deg_names:
        if name not in SUPPORTED_DEG_NAMES:
            raise ValueError(f"不支持的退化类型：{name}，当前支持：{SUPPORTED_DEG_NAMES}")

    if force_names is None:
        n = 1 if max_degs <= 1 else rng.randint(1, min(max_degs, len(deg_names)))
        names = rng.sample(list(deg_names), n)
    elif isinstance(force_names, str):
        names = [force_names]
    else:
        names = list(force_names)

    steps = []
    for name in names:
        if name not in deg_names:
            raise ValueError(f"force_names 包含不在 deg_names 中的类别：{name}")
        strong = rng.random() < strong_prob
        seed = rng.randint(1, 2**31 - 1)
        if name == "vi_noise":
            std = rng.uniform(18.0, 22.0) / 255.0
            poisson_value = _rng_randint(rng, 70, 91)
            steps.append({"name": name, "std": float(std), "poisson_value": int(poisson_value), "seed": seed})
        elif name == "ir_noise":
            poisson_value = _rng_randint(rng, 70, 91)
            steps.append({
                "name": name,
                "std": float(14.0 / 255.0),
                "poisson_value": int(poisson_value),
                "salt_prob": 1e-7,
                "pepper_prob": 0.0002,
                "seed": seed,
            })
        elif name == "vi_rain":
            value = _rng_randint(rng, 450, 551)
            length = _rng_randint(rng, 30, 51)
            angle = rng.uniform(-35.0, -25.0)
            beta = rng.uniform(0.6, 0.8)
            steps.append({"name": name, "value": int(value), "length": int(length), "angle": float(angle), "w": 3, "alpha": 0.85, "beta": float(beta), "seed": seed})
        elif name == "vi_haze":
            beta = rng.uniform(1.0, 2.0)
            airlight = rng.uniform(0.6, 0.9)
            steps.append({"name": name, "beta": float(beta), "airlight": float(airlight), "seed": seed})
        elif name == "vi_lowlight":
            factor = rng.uniform(0.58, 0.88) if not strong else rng.uniform(0.38, 0.58)
            gamma = rng.uniform(1.05, 1.45) if not strong else rng.uniform(1.45, 1.90)
            vignette = rng.uniform(0.00, 0.18) if not strong else rng.uniform(0.18, 0.30)
            steps.append({"name": name, "factor": float(factor), "gamma": float(gamma), "vignette": float(vignette), "cx": float(rng.uniform(0.42, 0.58)), "cy": float(rng.uniform(0.42, 0.58))})
        elif name == "vi_blur":
            # steps.append({"name": name, "length": 5, "angle": 20.0})
            steps.append({"name": name, "length": 9, "angle": 20.0})
        elif name == "vi_overlight":
            alpha = rng.uniform(1.3, 1.5)
            beta = rng.uniform(0.05, 0.2)
            steps.append({"name": name, "alpha": float(alpha), "beta": float(beta)})
        elif name == "vi_snow":
            density = rng.uniform(0.05, 0.15)
            u = rng.random()
            size = int(2 + (4 - 2) * (u ** 2))
            size = max(2, size)
            strength = rng.uniform(0.6, 0.85)
            steps.append({"name": name, "density": float(density), "size": int(size), "strength": float(strength), "seed": seed})
        elif name == "ir_stripnoise":
            beta = rng.uniform(5.0, 7.0)
            steps.append({"name": name, "beta": float(beta), "seed": seed})
        elif name == "ir_lowcontrast":
            alpha = rng.uniform(0.45, 0.55)
            beta = rng.uniform(70.0, 100.0) / 255.0
            steps.append({"name": name, "alpha": float(alpha), "beta": float(beta)})
        else:
            raise ValueError(f"未实现退化类型：{name}")

    active = {s["name"] for s in steps}
    return {"deg_names": deg_names, "steps": steps, "cross_valid": float(not (active & NOISE_LIKE_DEG_NAMES))}


def _noise_strength(img, out):
    diff = np.abs(out.astype(np.float32) - img.astype(np.float32))
    if diff.ndim == 3:
        diff = diff.mean(axis=2)
    return np.clip(diff / 0.35, 0.0, 1.0).astype(np.float32)


def _apply_vi_noise(img, step):
    rng = _rng_from_step(step)
    std = float(step["std"])
    poisson_value = int(step.get("poisson_value", 80))
    noisy = np.clip(img + rng.normal(0.0, std, size=img.shape).astype(np.float32), 0.0, 1.0)
    out = rng.poisson(noisy * poisson_value).astype(np.float32) / max(poisson_value, 1)
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out, _noise_strength(img, out)


def _apply_ir_noise(img, step):
    rng = _rng_from_step(step)
    std = float(step.get("std", 14.0 / 255.0))
    poisson_value = int(step.get("poisson_value", 80))
    out = np.clip(img + rng.normal(0.0, std, size=img.shape).astype(np.float32), 0.0, 1.0)
    out = rng.poisson(out * poisson_value).astype(np.float32) / max(poisson_value, 1)
    salt_mask = rng.rand(*img.shape) < float(step.get("salt_prob", 1e-7))
    pepper_mask = rng.rand(*img.shape) < float(step.get("pepper_prob", 0.0002))
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    out[salt_mask] = 1.0
    out[pepper_mask] = 0.0
    return out, _noise_strength(img, out)


def _apply_blur(img, step):
    length = int(step.get("length", 5))
    angle = float(step.get("angle", 20.0))
    kernel = _motion_blur_kernel(length, angle)
    out = np.clip(_filter2d_reflect(img, kernel), 0.0, 1.0).astype(np.float32)
    strength = np.full(img.shape[:2], min(length / 7.0, 1.0), dtype=np.float32)
    return out, strength


def _lowlight_field(h, w, step):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = xx / max(w - 1, 1)
    yy = yy / max(h - 1, 1)
    dist = (xx - float(step["cx"])) ** 2 + (yy - float(step["cy"])) ** 2
    dist = dist / (dist.max() + 1e-8)
    return np.clip(1.0 - float(step["vignette"]) * dist, 0.35, 1.0).astype(np.float32)


def _apply_lowlight(img, step):
    h, w = img.shape[:2]
    field = _lowlight_field(h, w, step)
    scale = float(step["factor"]) * field
    out = np.power(np.clip(img * scale[..., None], 0.0, 1.0), float(step["gamma"]))
    strength = np.clip(1.0 - field * float(step["factor"]), 0.0, 1.0).astype(np.float32)
    return out.astype(np.float32), strength


def _apply_overlight(img, step):
    out = np.clip(img * float(step["alpha"]) + float(step["beta"]), 0.0, 1.0).astype(np.float32)
    strength = np.clip(np.mean(out - img, axis=2), 0.0, 1.0).astype(np.float32)
    return out, strength


def _apply_lowcontrast(img, step):
    out = np.clip(img * float(step["alpha"]) + float(step["beta"]), 0.0, 1.0).astype(np.float32)
    strength = np.full(img.shape[:2], np.clip(1.0 - float(step["alpha"]), 0.0, 1.0), dtype=np.float32)
    return out, strength


def _apply_haze(img, step):
    img = _as_float(img)

    beta = float(step["beta"])
    air = float(step["airlight"])

    # 无 depth map 时不要用随机场，改用确定性伪深度先验。
    pseudo_depth = _pseudo_depth_for_haze(img)

    # Estimate atmospheric transmission from the pseudo-depth map.
    # t = exp(-min(1 - blur(depth), 0.7) * beta)
    depth_blur = _box_blur(pseudo_depth, ksize=22)
    trans = np.exp(
        -np.minimum(1.0 - depth_blur, 0.7) * beta
    ).astype(np.float32)

    trans = np.clip(trans, 0.0, 1.0)
    trans_map = _as_3d_mask(trans, img)

    # Blend scene radiance with airlight using the transmission map.
    # hazy_img = img * t + A * (1 - t)
    out = img * trans_map + air * (1.0 - trans_map)

    # M 的 haze 强度图：雾越重，1 - t 越大。
    strength = np.clip(1.0 - trans, 0.0, 1.0).astype(np.float32)

    return np.clip(out, 0.0, 1.0).astype(np.float32), strength


def _apply_rain(img, step):
    h, w = img.shape[:2]
    rng = _rng_from_step(step)
    noise = _rain_noise(h, w, float(step.get("value", 500)), rng)
    rain = _rain_blur(noise, length=int(step.get("length", 30)), angle=float(step.get("angle", -30.0)), w=int(step.get("w", 3))) / 255.0
    alpha = float(step.get("alpha", 0.85))
    beta = float(step.get("beta", 0.6)) / 255.0
    out = alpha * img + (1.0 - alpha) * _as_3d_mask(rain, img) + beta
    return np.clip(out, 0.0, 1.0).astype(np.float32), np.clip(rain, 0.0, 1.0).astype(np.float32)


def _apply_snow(img, step):
    h, w = img.shape[:2]
    rng = _rng_from_step(step)
    density = float(step["density"])
    size = int(step["size"])
    scale = size * _rng_randint(rng, 2, 4)
    h_small = max(1, h // max(scale, 1))
    w_small = max(1, w // max(scale, 1))
    base = rng.rand(h_small, w_small).astype(np.float32)
    base_im = Image.fromarray(np.clip(base * 255.0, 0, 255).astype(np.uint8)).convert("L")
    base = np.asarray(base_im.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    thresh = 1.0 - density * rng.uniform(0.8, 1.2)
    snow_mask = (base > thresh).astype(np.float32)
    snow_im = Image.fromarray(np.clip(snow_mask * 255.0, 0, 255).astype(np.uint8)).convert("L")
    snow_mask = np.asarray(snow_im.filter(ImageFilter.GaussianBlur(radius=float(size))), dtype=np.float32) / 255.0
    snow_mask = snow_mask / (snow_mask.max() + 1e-6)
    snow_alpha = np.clip(snow_mask * float(step["strength"]), 0.0, 1.0)
    snow_alpha_map = _as_3d_mask(snow_alpha, img)
    out = img * (1.0 - snow_alpha_map) + snow_alpha_map
    return np.clip(out, 0.0, 1.0).astype(np.float32), snow_alpha.astype(np.float32)


def _apply_stripnoise(img, step):
    rng = _rng_from_step(step)
    h, w = img.shape[:2]
    beta = float(step["beta"]) / 255.0
    noise_col = rng.normal(0.0, beta, size=(w,)).astype(np.float32)
    stripe = np.tile(noise_col[None, :], (h, 1))
    out = np.clip(img + stripe, 0.0, 1.0).astype(np.float32)
    strength = np.clip(np.abs(stripe) / max(8.0 / 255.0, 1e-6), 0.0, 1.0).astype(np.float32)
    return out, strength


def _apply_step(out, step):
    name = step["name"]
    if name == "vi_noise":
        return _apply_vi_noise(out, step)
    if name == "ir_noise":
        return _apply_ir_noise(out, step)
    if name == "vi_rain":
        return _apply_rain(out, step)
    if name == "vi_haze":
        return _apply_haze(out, step)
    if name == "vi_lowlight":
        return _apply_lowlight(out, step)
    if name == "vi_blur":
        return _apply_blur(out, step)
    if name == "vi_overlight":
        return _apply_overlight(out, step)
    if name == "vi_snow":
        return _apply_snow(out, step)
    if name == "ir_stripnoise":
        return _apply_stripnoise(out, step)
    if name == "ir_lowcontrast":
        return _apply_lowcontrast(out, step)
    raise ValueError(f"未实现退化类型：{name}")


def apply_recipe(img, recipe, deg_names=DEFAULT_DEG_NAMES, modality=None):
    img = _as_float(img)
    out = img.copy()
    deg_names = tuple(deg_names)
    full_map = np.zeros((len(deg_names), img.shape[0], img.shape[1]), dtype=np.float32)
    label = np.zeros((len(deg_names),), dtype=np.float32)

    for step in recipe["steps"]:
        name = step["name"]
        if name not in deg_names:
            continue
        # vi_* 只作用于可见光，ir_* 只作用于红外；不匹配模态时保持 clean。
        if modality is not None and _deg_modality(name) != modality:
            continue
        idx = deg_names.index(name)
        out, strength = _apply_step(out, step)
        label[idx] = 1.0
        full_map[idx] = np.maximum(full_map[idx], strength.astype(np.float32))
    return np.clip(out, 0.0, 1.0).astype(np.float32), label, full_map


def synthesize_degradation(img, deg_names=DEFAULT_DEG_NAMES, recipe=None, field_down=4, force_names=None, max_degs=1, rng=None, modality=None):
    if recipe is None:
        recipe = make_recipe(deg_names=deg_names, force_names=force_names, max_degs=max_degs, rng=rng)
    recipe = deepcopy(recipe)
    degraded, label, full_map = apply_recipe(img, recipe, deg_names=deg_names, modality=modality)
    weak_map = downsample_deg_map(full_map, field_down=field_down)
    return degraded, label, weak_map, recipe
