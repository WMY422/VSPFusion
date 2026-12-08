import math

import torch
from torch import nn
import torch.nn.functional as F


def timestep_embedding(timesteps, dim):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=timesteps.device).float()
        / max(half - 1, 1)
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def norm_layer(ch):
    groups = min(8, ch)
    while ch % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, ch)


def repeat_ir_to_rgb(ir):
    if ir.size(1) != 1:
        raise ValueError(f"IR 必须是 1 通道，当前 shape={tuple(ir.shape)}")
    return ir.repeat(1, 3, 1, 1)


def split_joint_state(x):
    # joint state 固定为 IR(1) + VIS RGB(3) + fused RGB(3) = 7 通道。
    if x.dim() != 4 or x.size(1) != 7:
        raise ValueError(
            "joint state 必须是 [B,7,H,W]，通道布局为 IR(1)+VIS(3)+fused RGB(3)，"
            f"当前 shape={tuple(x.shape)}"
        )
    return torch.split(x, [1, 3, 3], dim=1)


class TimeBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_ch):
        super().__init__()
        self.conv1 = nn.Sequential(
            norm_layer(in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_ch, out_ch))
        self.conv2 = nn.Sequential(
            norm_layer(out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(x)
        h = h + self.time(temb)[:, :, None, None]
        h = self.conv2(h)
        return h + self.skip(x)


class SharedEncoder(nn.Module):
    def __init__(self, in_ch=7, base=48, hidden=128, time_ch=192):
        super().__init__()
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        self.b1 = TimeBlock(base, base, time_ch)
        self.d1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.b2 = TimeBlock(base * 2, base * 2, time_ch)
        self.d2 = nn.Conv2d(base * 2, hidden, 3, stride=2, padding=1)
        self.b3 = TimeBlock(hidden, hidden, time_ch)

    def forward(self, x, temb):
        h = self.b1(self.in_conv(x), temb)
        h = self.b2(self.d1(h), temb)
        h = self.b3(self.d2(h), temb)
        return h

# expert 本身不直接输出图像，它只是把 shared feature 转成该退化专家自己的特征。
# class ExpertDecoder(nn.Module):
#     def __init__(self, ch=128, time_ch=192):
#         super().__init__()
#         self.b1 = TimeBlock(ch, ch, time_ch)
#         self.b2 = TimeBlock(ch, ch, time_ch)

#     def forward(self, x, temb):
#         return self.b2(self.b1(x, temb), temb)
class ExpertDecoder(nn.Module):
    """A degradation-specific decoder composed of three sequential blocks."""

    def __init__(self, ch=128, time_ch=192):
        super().__init__()
        self.b1 = TimeBlock(ch, ch, time_ch)
        self.b2 = TimeBlock(ch, ch, time_ch)
        self.b3 = TimeBlock(ch, ch, time_ch)

    def forward(self, x, temb):
        h = self.b1(x, temb)
        h = self.b2(h, temb)
        return self.b3(h, temb)
# 专家后的输出头
class CandidateHead(nn.Module):
    def __init__(self, in_ch, out_ch, mid=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(mid, out_ch, 3, padding=1),
        )

    def forward(self, x):
        return self.body(x)


def topk_mean(m, ratio=0.10):
    b, k, h, w = m.shape
    flat = m.reshape(b, k, h * w)
    n = max(1, int(flat.size(-1) * ratio))
    return flat.topk(n, dim=-1).values.mean(dim=-1)


class S2Net(nn.Module):
    """Stage2 多退化专家噪声/融合 mask 预测器。

    IR(1) + VIS RGB(3) + fused RGB(3) = 7 通道。
    """

    def __init__(
        self,
        in_ch=7,
        out_ch=7,
        k=3,
        base=48,
        hidden=128,
        time_ch=192,
        max_active=3,
        conflict_ch=16,
        use_conflict=True,
    ):
        super().__init__()
        if in_ch != 7 or out_ch != 7:
            raise ValueError(
                "S2Net 当前只支持 joint state 7 通道：IR(1)+VIS(3)+fused RGB(3)，"
                f"got in_ch={in_ch}, out_ch={out_ch}"
            )
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.k = int(k)
        self.max_active = int(max_active)
        self.conflict_ch = int(conflict_ch)
        self.use_conflict = bool(use_conflict)
        self.stage1_net = None
        self.last_selected_experts = None
        self.last_computed_experts = None
        self.last_weights = None
        self.last_kappa = None

        self.time_mlp = nn.Sequential(
            nn.Linear(base, time_ch),
            nn.SiLU(),
            nn.Linear(time_ch, time_ch),
        )
        self.encoder = SharedEncoder(in_ch=in_ch, base=base, hidden=hidden, time_ch=time_ch)
        self.experts = nn.ModuleList([ExpertDecoder(hidden, time_ch=time_ch) for _ in range(k)])

        self.noise_heads = nn.ModuleList([CandidateHead(hidden, out_ch, mid=base) for _ in range(k)])
        self.mask_heads = nn.ModuleList([CandidateHead(hidden, 1, mid=base) for _ in range(k)])

        # Shared projection used to compare complete joint-state noise predictions.
        self.psi = nn.Sequential(
            nn.Conv2d(out_ch, conflict_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(conflict_ch, conflict_ch, 1),
        )

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        # Ignore CA parameters from legacy checkpoints; CA is not part of this model.
        legacy_ca_prefixes = ("wq.", "wk.", "wv.", "consensus_attn.", "consensus_proj.")
        for state_key in list(state_dict):
            if any(state_key.startswith(prefix + item) for item in legacy_ca_prefixes):
                state_dict.pop(state_key)

        # Older checkpoints projected only the fused RGB (last three) noise channels.
        key = prefix + "psi.0.weight"
        old_weight = state_dict.get(key)
        new_weight = self.psi[0].weight
        if (
            old_weight is not None
            and old_weight.ndim == 4
            and old_weight.shape[0] == new_weight.shape[0]
            and old_weight.shape[1] == 3
            and new_weight.shape[1] == 7
            and old_weight.shape[2:] == new_weight.shape[2:]
        ):
            migrated = old_weight.new_zeros(new_weight.shape)
            migrated[:, 4:7].copy_(old_weight)
            state_dict[key] = migrated
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def attach_stage1(self, stage1_net):
        if "stage1_net" in self._modules:
            del self._modules["stage1_net"]
        # Stage1 只用于推理/路由得到 M，不写入 Stage2 checkpoint。
        self.__dict__["stage1_net"] = stage1_net

    def set_trainable_experts(self, active_indices):
        active = set(int(i) for i in active_indices)
        for idx, modules in enumerate(zip(self.experts, self.noise_heads, self.mask_heads)):
            trainable = idx in active
            for module in modules:
                for p in module.parameters():
                    p.requires_grad = trainable

    def _fallback_m(self, x, feat_hw):
        b = x.size(0)
        h, w = feat_hw
        if self.stage1_net is not None:
            with torch.no_grad():
                x_ir, x_vis, x_fused = split_joint_state(x)
                # Stage1 已改为 7 通道输入：[IR_deg(1), VIS_deg(3), Finit/Fused(3)]。
                stage1_input = torch.cat([x_ir, x_vis, x_fused], dim=1)
                out = self.stage1_net(stage1_input)
                if "M" not in out:
                    raise KeyError("Stage1 forward 必须返回 outputs['M']")
                return out["M"].detach()
        return x.new_full((b, self.k, h, w), 1.0 / max(self.k, 1))

    def _route_mask(self, m, route_label=None):
        b, k, _h, _w = m.shape
        score = topk_mean(m)
        max_active = min(self.max_active, k)
        if route_label is not None:
            if route_label.dim() == 1:
                route = F.one_hot(route_label.long(), num_classes=k).float()
            elif route_label.dim() == 2 and route_label.size(1) == k:
                route = (route_label.float() > 0.0).float()
            else:
                raise ValueError(
                    "route_label 应为 [B] 类别 id 或 [B,K] oracle multi-hot，"
                    f"当前 shape={tuple(route_label.shape)}"
                )
            route = route.to(device=m.device, dtype=m.dtype)
            empty = route.sum(dim=1) <= 0
            if empty.any():
                rows = torch.nonzero(empty, as_tuple=False).flatten()
                top1 = score[rows].topk(1, dim=1).indices.squeeze(1)
                route[rows] = 0.0
                route[rows, top1] = 1.0
            too_many = route.sum(dim=1) > max_active
            if too_many.any():
                rows = torch.nonzero(too_many, as_tuple=False).flatten()
                masked_score = score[rows].masked_fill(route[rows] <= 0, -1e9)
                idx = masked_score.topk(max_active, dim=1).indices
                route[rows] = 0.0
                route[rows[:, None], idx] = 1.0
        else:
            # 推理和 predicted routing 默认只取 Top-3；更多退化先留给后续消融。
            idx = score.topk(max_active, dim=1).indices
            route = torch.zeros_like(score)
            route.scatter_(1, idx, 1.0)

        self.last_selected_experts = [
            torch.nonzero(route_i > 0, as_tuple=False).flatten().detach().cpu().tolist()
            for route_i in route
        ]
        return route

    def _conflict_aggregate(self, eps, q_logits, m_full, route):
        b, k, c, h, w = eps.shape
        if c != 7:
            raise ValueError(f"候选 epsilon_i 必须是 7 通道，当前 shape={tuple(eps.shape)}")
        if q_logits.shape[2] != 1:
            raise ValueError(f"候选 q_i 必须是 1 通道 mask logit，当前 shape={tuple(q_logits.shape)}")

        route_map = route.view(b, k, 1, 1)
        m = m_full * route_map

        if self.use_conflict and k > 1:
            z = self.psi(eps.reshape(b * k, c, h, w)).reshape(
                b, k, self.conflict_ch, h, w
            )
            z = F.normalize(z, dim=2)
            pair_i, pair_j = torch.triu_indices(k, k, offset=1, device=eps.device)
            c_ij = (z[:, pair_i] * z[:, pair_j]).sum(dim=2)
            m_pair = m[:, pair_i] * m[:, pair_j]
            kappa = (m_pair * F.relu(-c_ij)).amax(dim=1, keepdim=True).clamp(0.0, 1.0)
        else:
            kappa = eps.new_zeros((b, 1, h, w))

        active_count = route.sum(dim=1, keepdim=True).clamp_min(1.0)
        uniform_weights = (route / active_count).view(b, k, 1, 1)
        prompt_weights = m / (m.sum(dim=1, keepdim=True) + 1e-6)
        w_i = (1.0 - kappa) * uniform_weights + kappa * prompt_weights

        pred_noise = (w_i.unsqueeze(2) * eps).sum(dim=1)
        q = (w_i.unsqueeze(2) * q_logits).sum(dim=1)
        self.last_weights = w_i.detach()
        self.last_kappa = kappa.detach()
        return pred_noise, torch.sigmoid(q)

    def _active_expert_ids(self, route):
        active = torch.nonzero(route.sum(dim=0) > 0, as_tuple=False).flatten()
        if active.numel() == 0:
            raise RuntimeError("当前 batch 没有任何激活 expert，请检查 route_label/M。")
        return active.detach().cpu().tolist()
    
    def _forward_active_experts(self, feat, temb, m_feat, route):
        """Run routed decoders independently, then coordinate their predictions with CNCM."""
        active_ids = self._active_expert_ids(route)

        expert_feat_list = []
        for idx in active_ids:
            h_i = self.experts[idx](feat, temb)
            expert_feat_list.append(h_i)

        expert_feat = torch.stack(expert_feat_list, dim=1)

        route_active = route[:, active_ids]
        m_active = m_feat[:, active_ids]

        eps_list = []
        q_list = []
        for local_idx, expert_id in enumerate(active_ids):
            h_i = expert_feat[:, local_idx]
            eps_list.append(self.noise_heads[expert_id](h_i))
            q_list.append(self.mask_heads[expert_id](h_i))

        eps = torch.stack(eps_list, dim=1)
        q_logits = torch.stack(q_list, dim=1)

        m_full = F.interpolate(m_active, size=eps.shape[-2:], mode="bilinear", align_corners=False)
        pred_noise, mask = self._conflict_aggregate(eps, q_logits, m_full, route_active)

        # last_weights 对外仍保持 [B,K,H,W]，方便和原始 deg_names 对齐。
        if self.last_weights is not None:
            full_weights = route.new_zeros((route.size(0), self.k, *self.last_weights.shape[-2:]))
            full_weights[:, active_ids] = self.last_weights
            self.last_weights = full_weights.detach()

        self.last_computed_experts = active_ids
        return pred_noise, mask

    # def _forward_active_experts(self, feat, temb, m_feat, route):
    #     # single/single_all 阶段不启用 consensus/conflict，只计算当前 batch 实际激活的 expert。
    #     # 聚合仍然复用同一套 w_i -> epsilon/mask 逻辑；只是把 inactive expert 从前向图里裁掉。
    #     active_ids = self._active_expert_ids(route)
    #     eps_list = []
    #     q_list = []
    #     for idx in active_ids:
    #         h_i = self.experts[idx](feat, temb)
    #         eps_list.append(self.noise_heads[idx](h_i))
    #         q_list.append(self.mask_heads[idx](h_i))

    #     eps = torch.stack(eps_list, dim=1)
    #     q_logits = torch.stack(q_list, dim=1)
    #     route_active = route[:, active_ids]
    #     m_active = m_feat[:, active_ids]
    #     m_full = F.interpolate(m_active, size=eps.shape[-2:], mode="bilinear", align_corners=False)
    #     pred_noise, mask = self._conflict_aggregate(eps, q_logits, m_full, route_active)

    #     # last_weights 对外仍保持 [B,K,H,W]，方便调试时和原始 deg_names 对齐。
    #     if self.last_weights is not None:
    #         full_weights = route.new_zeros((route.size(0), self.k, *self.last_weights.shape[-2:]))
    #         full_weights[:, active_ids] = self.last_weights
    #         self.last_weights = full_weights.detach()

    #     self.last_computed_experts = active_ids
    #     return pred_noise, mask


    # def _forward_active_experts(self, feat, temb, m_feat, route):
    #     # single/single_all 阶段不启用 consensus/conflict，只计算当前 batch 实际激活的 expert。
    #     # 聚合仍然复用同一套 w_i -> epsilon/mask 逻辑；只是把 inactive expert 从前向图里裁掉。
    #     active_ids = self._active_expert_ids(route)
    #     eps_list = []
    #     q_list = []
    #     for idx in active_ids:
    #         h_i = self.experts[idx](feat, temb)
    #         eps_list.append(self.noise_heads[idx](h_i))
    #         q_list.append(self.mask_heads[idx](h_i))

    #     eps = torch.stack(eps_list, dim=1)
    #     q_logits = torch.stack(q_list, dim=1)
    #     route_active = route[:, active_ids]
    #     m_active = m_feat[:, active_ids]
    #     m_full = F.interpolate(m_active, size=eps.shape[-2:], mode="bilinear", align_corners=False)
    #     pred_noise, mask = self._conflict_aggregate(eps, q_logits, m_full, route_active)

    #     # last_weights 对外仍保持 [B,K,H,W]，方便调试时和原始 deg_names 对齐。
    #     if self.last_weights is not None:
    #         full_weights = route.new_zeros((route.size(0), self.k, *self.last_weights.shape[-2:]))
    #         full_weights[:, active_ids] = self.last_weights
    #         self.last_weights = full_weights.detach()

    #     self.last_computed_experts = active_ids
    #     return pred_noise, mask

    def forward(self, x, t, M=None, route_label=None, debug=False):
        if x.dim() != 4 or x.size(1) != 7:
            raise ValueError(
                "S2Net input 必须是 [B,7,H,W]：IR(1)+VIS RGB(3)+fused RGB(3)，"
                f"当前 shape={tuple(x.shape)}"
            )
        b = x.size(0)
        if t.dim() == 0:
            t = t.view(1).expand(b)
        elif t.numel() == 1 and b != 1:
            t = t.reshape(1).expand(b)
        elif t.numel() != b:
            raise ValueError(f"timestep shape 与 batch 不匹配：t={tuple(t.shape)}, batch={b}")

        temb = self.time_mlp(timestep_embedding(t, self.time_mlp[0].in_features))
        feat = self.encoder(x, temb)
        _b, _c, hf, wf = feat.shape
        if M is None:
            M = self._fallback_m(x, (hf, wf))
        M = M.to(x.device).float()
        if M.dim() != 4 or M.size(0) != b or M.size(1) != self.k:
            raise ValueError(
                f"M 必须是 [B,K,h,w] 且 K={self.k}，当前 shape={tuple(M.shape)}"
            )

        m_feat = F.interpolate(M, size=(hf, wf), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        route = self._route_mask(m_feat, route_label=route_label)

        pred_noise, mask = self._forward_active_experts(feat, temb, m_feat, route)
        if pred_noise.size(1) != 7 or mask.size(1) != 1:
            raise ValueError(
                f"S2Net final 输出 shape 错误：e={tuple(pred_noise.shape)}, mask={tuple(mask.shape)}"
            )

        if debug:
            print(f"[S2Net] input shape: {tuple(x.shape)}")
            print(f"[S2Net] M shape: {tuple(M.shape)}")
            print(f"[S2Net] feature shape: {tuple(feat.shape)}")
            print(f"[S2Net] e shape: {tuple(pred_noise.shape)}")
            print(f"[S2Net] mask shape: {tuple(mask.shape)}")
            print(f"[S2Net] selected expert ids: {self.last_selected_experts}")
            print(f"[S2Net] computed expert ids: {self.last_computed_experts}")
        return pred_noise, mask
