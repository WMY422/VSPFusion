import torch
from torch import nn
import torch.nn.functional as F
from math import exp

try:
    import kornia
except Exception:
    kornia = None


def to_gray(x):
    if x.size(1) == 1:
        return x
    if x.size(1) != 3:
        raise ValueError(f"to_gray 只支持 1 或 3 通道，当前 shape={tuple(x.shape)}")
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ensure_rgb(x):
    if x.size(1) == 3:
        return x
    if x.size(1) == 1:
        return x.repeat(1, 3, 1, 1)
    raise ValueError(f"ensure_rgb 只支持 1 或 3 通道，当前 shape={tuple(x.shape)}")


def repeat_ir_to_rgb(ir):
    if ir.size(1) == 1:
        return ir.repeat(1, 3, 1, 1)
    if ir.size(1) == 3:
        return ir
    raise ValueError(f"IR clean/rec 只能是 1 或 3 通道，当前 shape={tuple(ir.shape)}")


def rgb_to_ycbcr(image):
    image = ensure_rgb(image)

    r = image[:, 0, :, :]
    g = image[:, 1, :, :]
    b = image[:, 2, :, :]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    return torch.stack((y, cb, cr), dim=1)


def _mean_gray_for_mask(x):
    """
    它不是使用加权 RGB2Gray，而是直接 torch.mean(image, dim=1)。
    """
    if x.size(1) == 1:
        return x
    if x.size(1) == 3:
        return torch.mean(x, dim=1, keepdim=True)
    raise ValueError(f"_mean_gray_for_mask 只支持 1 或 3 通道，当前 shape={tuple(x.shape)}")


class LColor(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, image_visible, image_fused):
        image_visible = ensure_rgb(image_visible)
        image_fused = ensure_rgb(image_fused)

        ycbcr_visible = rgb_to_ycbcr(image_visible)
        ycbcr_fused = rgb_to_ycbcr(image_fused)

        cb_visible = ycbcr_visible[:, 1, :, :]
        cr_visible = ycbcr_visible[:, 2, :, :]
        cb_fused = ycbcr_fused[:, 1, :, :]
        cr_fused = ycbcr_fused[:, 2, :, :]

        loss_cb = F.l1_loss(cb_visible, cb_fused)
        loss_cr = F.l1_loss(cr_visible, cr_fused)

        return loss_cb + loss_cr


class LIntensity(nn.Module):
    """

    mask = gray_infrared > gray_visible
    target = mask * infrared + (1 - mask) * visible

    注意：
    - visible 是 RGB；
    - infrared 可以是 1 通道；
    - PyTorch 会把 [B,1,H,W] infrared broadcast 到 RGB。
    """

    def __init__(self):
        super().__init__()

    def forward(self, image_visible, image_infrared, image_fused):
        image_visible = ensure_rgb(image_visible)
        image_fused = ensure_rgb(image_fused)

        gray_visible = _mean_gray_for_mask(image_visible)
        gray_infrared = _mean_gray_for_mask(image_infrared)

        mask = (gray_infrared > gray_visible).float()

        fused_target = mask * image_infrared + (1.0 - mask) * image_visible

        return F.l1_loss(fused_target, image_fused)


class LGradPosition(nn.Module):
    """

    分别计算 x/y Sobel：
    loss = L1(grad_x_fused, max(grad_x_A, grad_x_B))
         + L1(grad_y_fused, max(grad_y_A, grad_y_B))
    """

    def __init__(self):
        super().__init__()

        sobel_x = torch.FloatTensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1],
        ]).view(1, 1, 3, 3)

        sobel_y = torch.FloatTensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1],
        ]).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.padding = (1, 1, 1, 1)

    def gradient(self, image):
        if image.size(1) != 1:
            image = to_gray(image)

        image = F.pad(image, self.padding, mode="replicate")
        grad_x = F.conv2d(image, self.sobel_x.to(dtype=image.dtype), padding=0)
        grad_y = F.conv2d(image, self.sobel_y.to(dtype=image.dtype), padding=0)

        return torch.abs(grad_x), torch.abs(grad_y)

    def forward(self, image_visible_gray, image_infrared_gray, image_fused_gray):
        grad_vis_x, grad_vis_y = self.gradient(image_visible_gray)
        grad_ir_x, grad_ir_y = self.gradient(image_infrared_gray)
        grad_fuse_x, grad_fuse_y = self.gradient(image_fused_gray)

        loss_x = F.l1_loss(grad_fuse_x, torch.max(grad_vis_x, grad_ir_x))
        loss_y = F.l1_loss(grad_fuse_y, torch.max(grad_vis_y, grad_ir_y))

        return loss_x + loss_y


class JointGrad(nn.Module):
    """
    CHITNet 风格 JointGrad。

    在 Laplacian 域逐像素选择 IR/VIS 中响应更强的结构作为目标，
    作为现有 Sobel joint-gradient 的补充。默认只在灰度强度域计算，
    避免把 VIS 色彩边缘直接强压到 fused RGB。
    """

    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        kernel = torch.FloatTensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0],
        ]).view(1, 1, 3, 3)
        self.register_buffer("lap_kernel", kernel)

    def laplacian(self, x):
        if x.size(1) != 1:
            x = to_gray(x)
        if kornia is not None:
            return kornia.filters.laplacian(x, 3)
        kernel = self.lap_kernel.to(device=x.device, dtype=x.dtype).repeat(x.size(1), 1, 1, 1)
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, kernel, padding=0, groups=x.size(1))

    def forward(self, im_fus, im_ir, im_vi):
        ir_lap = self.laplacian(im_ir)
        vi_lap = self.laplacian(im_vi)
        fus_lap = self.laplacian(im_fus)
        ir_grad = torch.abs(ir_lap)
        vi_grad = torch.abs(vi_lap)
        joint_grad = torch.where(ir_grad - vi_grad >= 0, ir_lap, vi_lap)
        return self.l1_loss(joint_grad, fus_lap)


def gaussian(window_size, sigma):
    gauss = torch.Tensor([
        exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
        for x in range(window_size)
    ])
    return gauss / gauss.sum()


def create_window(window_size, channel=1, device=None, dtype=None):
    _1d_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2d_window = _1d_window.mm(_1d_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2d_window.expand(channel, 1, window_size, window_size).contiguous()

    if device is not None:
        window = window.to(device)
    if dtype is not None:
        window = window.to(dtype=dtype)

    return window


def ssim_loss(img1, img2, window_size=48, size_average=True, val_range=None):
    """
    """

    if img1.size(1) != img2.size(1):
        if img1.size(1) == 1 and img2.size(1) == 3:
            img1 = img1.repeat(1, 3, 1, 1)
        elif img1.size(1) == 3 and img2.size(1) == 1:
            img2 = img2.repeat(1, 3, 1, 1)
        else:
            raise ValueError(
                f"SSIM 通道不匹配且无法自动扩展：img1={tuple(img1.shape)}, img2={tuple(img2.shape)}"
            )

    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1

        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0

        value_range = max_val - min_val
    else:
        value_range = val_range

    _, channel, height, width = img1.size()
    real_size = min(window_size, height, width)

    window = create_window(
        real_size,
        channel=channel,
        device=img1.device,
        dtype=img1.dtype,
    )

    mu1 = F.conv2d(img1, window, padding=0, groups=channel)
    mu2 = F.conv2d(img2, window, padding=0, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=0, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=0, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=0, groups=channel) - mu1_mu2

    c1 = (0.01 * value_range) ** 2
    c2 = (0.03 * value_range) ** 2

    v1 = 2.0 * sigma12 + c2
    v2 = sigma1_sq + sigma2_sq + c2

    ssim_map = ((2 * mu1_mu2 + c1) * v1) / ((mu1_sq + mu2_sq + c1) * v2)

    if size_average:
        ssim_value = ssim_map.mean()
    else:
        ssim_value = ssim_map.mean(1).mean(1).mean(1)

    return 1.0 - ssim_value


class LSSIM(nn.Module):
    def __init__(self, window_size=48, size_average=True, val_range=None):
        super().__init__()
        self.window_size = int(window_size)
        self.size_average = size_average
        self.val_range = val_range

    def forward(self, img1, img2):
        return ssim_loss(
            img1,
            img2,
            window_size=self.window_size,
            size_average=self.size_average,
            val_range=self.val_range,
        )


class S2Loss(nn.Module):
    """
    Stage2 loss.

    保留原来的 source reconstruction loss；

        L_fusion = 8 * L_intensity
                 + 1 * (SSIM(VIS, F) + SSIM(IR_gray, F_gray))
                 + 10 * L_grad_position
                 + 2 * L_joint_grad

    color 部分仍然作为单独项返回给 forward：

        L_color = L1(Cb_VIS, Cb_F) + L1(Cr_VIS, Cr_F)

    forward 返回逻辑保持：
        total = lambda_source * loss_source
              + lambda_fusion * loss_fusion
              + lambda_color * loss_color

    建议默认：
        lambda_source = 5
        lambda_fusion = 1
        lambda_color = 12
    """

    def __init__(
        self,
        lambda_source=5.0,
        lambda_fusion=1.0,
        lambda_color=12.0,
        lambda_ir_source=1.0,
        lambda_vi_source=1.0,
        max_ratio=8.0,
        ssim_ratio=1.0,
        ssim_vis_ratio=1.0,
        ssim_ir_ratio=1.0,
        # grad_ratio=10.0,
        grad_ratio=10.0,
        joint_grad_ratio=2.0,
        ssim_window_size=48,
    ):
        super().__init__()

        self.lambda_source = float(lambda_source)
        self.lambda_fusion = float(lambda_fusion)
        self.lambda_color = float(lambda_color)
        self.lambda_ir_source = float(lambda_ir_source)
        self.lambda_vi_source = float(lambda_vi_source)

        self.max_ratio = float(max_ratio)
        self.ssim_ratio = float(ssim_ratio)
        self.ssim_vis_ratio = float(ssim_vis_ratio)
        self.ssim_ir_ratio = float(ssim_ir_ratio)
        self.grad_ratio = float(grad_ratio)
        self.joint_grad_ratio = float(joint_grad_ratio)

        self.loss_func_ssim = LSSIM(window_size=ssim_window_size)
        self.loss_func_grad = LGradPosition()
        self.loss_func_joint_grad = JointGrad()
        self.loss_func_max = LIntensity()
        self.loss_func_color = LColor()

    def _source_targets(self, batch):
        clean_ir = batch.get("ir_clean", batch["ir"])
        clean_vis = batch.get("vi_clean", batch["vi"])
        return clean_ir, clean_vis

    def source_loss(self, outputs, batch):
        """
        保持你原来的 source 逻辑不变。
        """
        clean_ir, clean_vis = self._source_targets(batch)

        rec_ir = outputs["x_ir_rec"]
        rec_vis = outputs["x_vis_rec"]

        if rec_ir.size(1) != 1:
            raise ValueError(f"x_ir_rec 必须是 [B,1,H,W]，当前 shape={tuple(rec_ir.shape)}")
        if rec_vis.size(1) != 3:
            raise ValueError(f"x_vis_rec 必须是 [B,3,H,W]，当前 shape={tuple(rec_vis.shape)}")

        clean_ir = to_gray(clean_ir)

        if clean_vis.size(1) != 3:
            raise ValueError(f"clean VIS 必须是 RGB 3 通道，当前 shape={tuple(clean_vis.shape)}")

        return self.lambda_ir_source * F.l1_loss(rec_ir, clean_ir) + self.lambda_vi_source * F.l1_loss(rec_vis, clean_vis)

    def fusion_loss(self, fused_rgb, clean_ir, clean_vis):
        """

        注意：
        - 使用 clean_ir / clean_vis，而不是 degraded ir / vi；
        - Gradient 使用 x/y 分离 Sobel；
        - SSIM 同时约束 VIS-RGB 与 IR-gray。
        """
        if fused_rgb.size(1) != 3:
            raise ValueError(f"fused_rgb 必须是 [B,3,H,W]，当前 shape={tuple(fused_rgb.shape)}")
        if clean_vis.size(1) != 3:
            raise ValueError(f"clean VIS 必须是 RGB 3 通道，当前 shape={tuple(clean_vis.shape)}")

        clean_ir_gray = to_gray(clean_ir)
        clean_vis_gray = to_gray(clean_vis)
        fused_gray = to_gray(fused_rgb)

        loss_max = self.max_ratio * self.loss_func_max(
            image_visible=clean_vis,
            image_infrared=clean_ir_gray,
            image_fused=fused_rgb,
        )

        loss_ssim_vis = self.loss_func_ssim(clean_vis, fused_rgb)
        loss_ssim_ir = self.loss_func_ssim(clean_ir_gray, fused_gray)

        loss_ssim = self.ssim_ratio * (
            self.ssim_vis_ratio * loss_ssim_vis
            + self.ssim_ir_ratio * loss_ssim_ir
        )

        loss_grad = self.grad_ratio * self.loss_func_grad(
            clean_vis_gray,
            clean_ir_gray,
            fused_gray,
        )

        loss_joint_grad = self.joint_grad_ratio * self.loss_func_joint_grad(
            fused_gray,
            clean_ir_gray,
            clean_vis_gray,
        )

        loss_total = loss_max + loss_ssim + loss_grad + loss_joint_grad

        return (
            loss_total,
            loss_max.detach(),
            loss_ssim.detach(),
            loss_grad.detach(),
            loss_joint_grad.detach(),
        )

    def color_loss_ycbcr(self, image_visible, image_fused):
        """
        只约束 visible 与 fused 的 Cb/Cr。
        """
        return self.loss_func_color(image_visible, image_fused)

    def forward(self, outputs, batch):
        required = ("x_ir_rec", "x_vis_rec", "fused_rgb")
        for key in required:
            if key not in outputs:
                raise KeyError(f"S2Loss 需要 outputs['{key}']")

        clean_ir, clean_vis = self._source_targets(batch)

        loss_source = self.source_loss(outputs, batch)

        loss_fusion, l_int, l_ssim, l_grad, l_joint_grad = self.fusion_loss(
            outputs["fused_rgb"],
            clean_ir,
            clean_vis,
        )

        loss_color = self.color_loss_ycbcr(
            clean_vis,
            outputs["fused_rgb"],
        )

        total = (
            self.lambda_source * loss_source
            + self.lambda_fusion * loss_fusion
            + self.lambda_color * loss_color
        )

        logs = {
            "loss": total.detach(),
            "source_loss": loss_source.detach(),
            "fusion_loss": loss_fusion.detach(),

            # 保留原有命名，避免训练代码取 key 报错。
            "fusion_int": l_int,
            "fusion_grad": l_grad,

            "fusion_ssim": l_ssim,
            "fusion_joint_grad": l_joint_grad,
            "color_loss": loss_color.detach(),
        }

        return total, logs

