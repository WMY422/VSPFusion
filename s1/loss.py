# import torch
# from torch import nn
# import torch.nn.functional as F
# from torchvision.utils import save_image

# def gradient_map(x):
#     c = x.size(1)
#     kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device)
#     ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device)
#     kx = kx.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
#     ky = ky.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
#     gx = F.conv2d(x, kx, padding=1, groups=c)
#     gy = F.conv2d(x, ky, padding=1, groups=c)
#     return gx.abs() + gy.abs()


# def topk_mean(m, ratio=0.10):
#     b, k, h, w = m.shape
#     flat = m.reshape(b, k, h * w)
#     n = max(1, int(flat.size(-1) * ratio))
#     return flat.topk(n, dim=-1).values.mean(dim=-1)


# class Stage1Loss(nn.Module):
#     def __init__(
#         self,
#         lambda_clean=2.0,
#         lambda_deg=1.0,
#         lambda_res=0.5,
#         # lambda_grad=0.2,
#         lambda_field=0.7,
#         lambda_map=0.5,
#         lambda_cross=0,
#     ):
#         super().__init__()
#         self.lambda_clean = lambda_clean
#         self.lambda_deg = lambda_deg
#         self.lambda_res = lambda_res
#         # self.lambda_grad = lambda_grad
#         self.lambda_field = lambda_field
#         self.lambda_map = lambda_map
#         self.lambda_cross = lambda_cross

#     def _basic_loss(self, outputs, clean, deg, label, deg_map, suffix=""):
#         clean_hat = outputs[f"clean_hat{suffix}"]
#         deg_hat = outputs[f"deg_hat{suffix}"]
#         deg_res_hat = outputs[f"deg_res_hat{suffix}"]
#         m = outputs[f"M{suffix}"]
#         l_clean = F.l1_loss(clean_hat, clean)
#         l_deg = F.l1_loss(deg_hat, deg)
#         l_resdeg = F.l1_loss(deg_res_hat, deg - clean)
#         # l_grad = F.l1_loss(gradient_map(clean_hat), gradient_map(clean))
#         l_decomp = self.lambda_clean * l_clean + self.lambda_deg * l_deg + self.lambda_res * l_resdeg# + self.lambda_grad * l_grad

#         score = topk_mean(m)
#         # print("score:", score[0])
#         l_cls = F.binary_cross_entropy(score.clamp(1e-6, 1 - 1e-6), label)
#         l_map = F.l1_loss(m, deg_map)
#         l_field = l_cls + self.lambda_map * l_map
#         return l_decomp, l_field, {
#             f"l_clean{suffix}": l_clean.detach(),
#             f"l_deg{suffix}": l_deg.detach(),
#             # f"l_grad{suffix}": l_grad.detach(),
#             f"l_field{suffix}": l_field.detach(),
#         }

#     def _cross_loss(self, outputs, batch):
#         if "cross_ab" not in outputs or "cross_ba" not in outputs:
#             return outputs["clean_hat"].new_tensor(0.0)
#         valid = batch.get("cross_valid")
#         if valid is None:
#             return outputs["clean_hat"].new_tensor(0.0)
#         valid = valid.to(outputs["clean_hat"].device).view(-1)
#         if valid.sum() < 0.5:
#             return outputs["clean_hat"].new_tensor(0.0)

#         # 交叉重建：同一 recipe r 下，用 A 的退化分支作用到 B 的内容分支，重建 Y_b；反向同理。
#         # noise 因为空间随机纹理不稳定，dataset 会把 cross_valid 置 0，避免错误监督。
#         loss_ab = (outputs["cross_ab"] - batch["finit_deg_b"].to(outputs["cross_ab"].device)).abs().mean(dim=(1, 2, 3))
#         loss_ba = (outputs["cross_ba"] - batch["finit_deg"].to(outputs["cross_ba"].device)).abs().mean(dim=(1, 2, 3))
#         return ((loss_ab + loss_ba) * valid).sum() / (2.0 * valid.sum().clamp_min(1.0))

#     def forward(self, outputs, batch):
#         device = outputs["clean_hat"].device
#         clean = batch["finit_clean"].to(device)
#         deg = batch["finit_deg"].to(device)
#         label = batch["deg_label"].to(device)
#         deg_map = batch["deg_map"].to(device)
#         l_decomp, l_field, logs = self._basic_loss(outputs, clean, deg, label, deg_map)

#         if "clean_hat_b" in outputs:
#             l_decomp_b, l_field_b, logs_b = self._basic_loss(
#                 outputs,
#                 batch["finit_clean_b"].to(device),
#                 batch["finit_deg_b"].to(device),
#                 batch["deg_label_b"].to(device),
#                 batch["deg_map_b"].to(device),
#                 suffix="_b",
#             )
#             l_decomp = 0.5 * (l_decomp + l_decomp_b)
#             l_field = 0.5 * (l_field + l_field_b)
#             logs.update(logs_b)

#         # l_cross = self._cross_loss(outputs, batch)
#         # total = l_decomp + self.lambda_field * l_field + self.lambda_cross * l_cross
#         total = l_decomp + self.lambda_field * l_field
#         logs.update({
#             "loss": total.detach(),
#             "l_decomp": l_decomp.detach(),
#             "l_field": l_field.detach(),
#             # "l_cross": l_cross.detach(),
#         })
#         return total, logs

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.utils import save_image

def gradient_map(x):
    c = x.size(1)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device)
    kx = kx.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    ky = ky.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return gx.abs() + gy.abs()


def topk_mean(m, ratio=0.10):
    b, k, h, w = m.shape
    flat = m.reshape(b, k, h * w)
    n = max(1, int(flat.size(-1) * ratio))
    return flat.topk(n, dim=-1).values.mean(dim=-1)


class Stage1Loss(nn.Module):
    def __init__(
        self,
        lambda_clean=2.0,
        lambda_deg=1.0,
        lambda_res=0.0,
        # lambda_grad=0.2,
        lambda_field=0.7,
        lambda_map=0.5,
        lambda_neg=0.05,
        lambda_cross=0,
    ):
        super().__init__()
        self.lambda_clean = lambda_clean
        self.lambda_deg = lambda_deg
        self.lambda_res = lambda_res
        # self.lambda_grad = lambda_grad
        self.lambda_field = lambda_field
        self.lambda_map = lambda_map
        self.lambda_neg = lambda_neg
        self.lambda_cross = lambda_cross

    def _basic_loss(self, outputs, clean, deg, label, deg_map, suffix=""):
        clean_hat = outputs[f"clean_hat{suffix}"]
        deg_hat = outputs[f"deg_hat{suffix}"]
        deg_res_hat = outputs[f"deg_res_hat{suffix}"]
        m = outputs[f"M{suffix}"]
        l_clean = F.l1_loss(clean_hat, clean)
        l_deg = F.l1_loss(deg_hat, deg)
        l_resdeg = (
            F.l1_loss(deg_res_hat, deg - clean)
            if self.lambda_res != 0
            else clean_hat.new_zeros(())
        )
        # l_grad = F.l1_loss(gradient_map(clean_hat), gradient_map(clean))
        l_decomp = self.lambda_clean * l_clean + self.lambda_deg * l_deg + self.lambda_res * l_resdeg# + self.lambda_grad * l_grad

        score = topk_mean(m)
        # 10 类单退化时每个样本通常只有 1 个正类；如果直接对全部通道 mean，
        # inactive 通道会压过 active 通道，M 很容易整体变黑。
        bce = F.binary_cross_entropy(score.clamp(1e-6, 1 - 1e-6), label, reduction="none")
        pos = label > 0.5
        neg = ~pos
        l_cls_pos = bce[pos].mean() if pos.any() else bce.new_tensor(0.0)
        l_cls_neg = bce[neg].mean() if neg.any() else bce.new_tensor(0.0)
        l_cls = 0.5 * (l_cls_pos + l_cls_neg)

        active = label[:, :, None, None]
        pos_denom = active.sum() * m.size(-2) * m.size(-1)
        if pos_denom.item() > 0:
            l_map_pos = ((m - deg_map).abs() * active).sum() / pos_denom.clamp_min(1.0)
        else:
            l_map_pos = m.new_tensor(0.0)
        inactive = 1.0 - active
        neg_denom = inactive.sum() * m.size(-2) * m.size(-1)
        l_map_neg = (m * inactive).sum() / neg_denom.clamp_min(1.0)
        l_map = l_map_pos + self.lambda_neg * l_map_neg
        l_field = l_cls + self.lambda_map * l_map
        return l_decomp, l_field, {
            f"l_clean{suffix}": l_clean.detach(),
            f"l_deg{suffix}": l_deg.detach(),
            # f"l_grad{suffix}": l_grad.detach(),
            f"l_field{suffix}": l_field.detach(),
            f"l_cls{suffix}": l_cls.detach(),
            f"l_cls_pos{suffix}": l_cls_pos.detach(),
            f"l_cls_neg{suffix}": l_cls_neg.detach(),
            f"l_map{suffix}": l_map.detach(),
            f"l_map_pos{suffix}": l_map_pos.detach(),
            f"l_map_neg{suffix}": l_map_neg.detach(),
        }

    def _cross_loss(self, outputs, batch):
        if "cross_ab" not in outputs or "cross_ba" not in outputs:
            return outputs["clean_hat"].new_tensor(0.0)
        valid = batch.get("cross_valid")
        if valid is None:
            return outputs["clean_hat"].new_tensor(0.0)
        valid = valid.to(outputs["clean_hat"].device).view(-1)
        if valid.sum() < 0.5:
            return outputs["clean_hat"].new_tensor(0.0)

        # 交叉重建：同一 recipe r 下，用 A 的退化分支作用到 B 的内容分支，重建 Y_b；反向同理。
        # noise 因为空间随机纹理不稳定，dataset 会把 cross_valid 置 0，避免错误监督。
        loss_ab = (outputs["cross_ab"] - batch["finit_deg_b"].to(outputs["cross_ab"].device)).abs().mean(dim=(1, 2, 3))
        loss_ba = (outputs["cross_ba"] - batch["finit_deg"].to(outputs["cross_ba"].device)).abs().mean(dim=(1, 2, 3))
        return ((loss_ab + loss_ba) * valid).sum() / (2.0 * valid.sum().clamp_min(1.0))

    def forward(self, outputs, batch):
        device = outputs["clean_hat"].device
        clean = batch["finit_clean"].to(device)
        deg = batch["finit_deg"].to(device)
        label = batch["deg_label"].to(device)
        deg_map = batch["deg_map"].to(device)
        l_decomp, l_field, logs = self._basic_loss(outputs, clean, deg, label, deg_map)

        if "clean_hat_b" in outputs:
            l_decomp_b, l_field_b, logs_b = self._basic_loss(
                outputs,
                batch["finit_clean_b"].to(device),
                batch["finit_deg_b"].to(device),
                batch["deg_label_b"].to(device),
                batch["deg_map_b"].to(device),
                suffix="_b",
            )
            l_decomp = 0.5 * (l_decomp + l_decomp_b)
            l_field = 0.5 * (l_field + l_field_b)
            logs.update(logs_b)

        l_cross = self._cross_loss(outputs, batch)
        total = l_decomp + self.lambda_field * l_field + self.lambda_cross * l_cross
        logs.update({
            "loss": total.detach(),
            "l_decomp": l_decomp.detach(),
            "l_field": l_field.detach(),
            "l_cross": l_cross.detach(),
        })
        return total, logs


