import torch
from torch import nn

from s2.net import repeat_ir_to_rgb, split_joint_state


class Step(nn.Module):
    """One reverse diffusion step."""

    def __init__(self, t):
        super().__init__()
        self.t = int(t)

    def forward(self, x, model, alpha_bar, M=None, route_label=None, use_amp=False, debug=False):
        if x.dim() != 4 or x.size(1) != 7:
            raise ValueError(
                "Step 输入必须是 7 通道 joint state：IR(1)+VIS(3)+fused RGB(3)，"
                f"当前 shape={tuple(x.shape)}"
            )

        amp_enabled = bool(use_amp) and x.is_cuda
        with torch.amp.autocast("cuda", enabled=amp_enabled, cache_enabled=False):
            cur_alpha_bar = alpha_bar[self.t]
            prev_alpha_bar = alpha_bar[self.t - 1]
            t_tensor = torch.full((x.size(0),), self.t, device=x.device, dtype=torch.long)
            e, mask = model(x, t_tensor, M=M, route_label=route_label, debug=debug)

            if e.shape != x.shape:
                raise ValueError(f"S2Net e shape 必须等于 joint state，e={tuple(e.shape)}, x={tuple(x.shape)}")
            if mask.dim() != 4 or mask.size(1) != 1 or mask.shape[-2:] != x.shape[-2:]:
                raise ValueError(f"mask 必须是 [B,1,H,W]，当前 shape={tuple(mask.shape)}")

            x0 = (x - (1.0 - cur_alpha_bar).pow(0.5) * e) / cur_alpha_bar.pow(0.5)
            x_ir, x_vis, x_fused = split_joint_state(x0)

            # mask 保留为非投影融合分支：mask 是 1 通道，broadcast 到 RGB fused state。
            x_ir_rgb = repeat_ir_to_rgb(x_ir)
            x_f_mask = mask * x_ir_rgb + (1.0 - mask) * x_vis
            x_fused = 0.5 * x_fused + 0.5 * x_f_mask
            x0 = torch.cat([x_ir, x_vis, x_fused], dim=1)

            x_prev = prev_alpha_bar.pow(0.5) * x0 + (1.0 - prev_alpha_bar).pow(0.5) * e
            return x_prev, {"e": e, "mask": mask, "x0": x0}


class Net(nn.Module):
    """Diffusion fusion model with RGB output.

    forward 输入:
        x_ir  : [B,1,H,W]
        x_vis : [B,3,H,W]

    joint state 固定为 IR(1)+VIS RGB(3)+fused RGB(3)=7 通道。
    """

    def __init__(self, T, unet, debug_shapes=False):
        super().__init__()
        self.T = int(T)
        if self.T <= 0:
            raise ValueError(f"T 必须为正整数，当前 T={T}")
        self.body = nn.ModuleList([Step(self.T - i) for i in range(self.T)])
        self.input_help_scale_factor = nn.Parameter(torch.tensor([1.0]))
        self.merge_scale_factor = nn.Parameter(torch.tensor([0.0]))
        self.alpha = nn.Parameter(torch.full((self.T,), 0.5))
        self.unet = unet
        self.debug_shapes = bool(debug_shapes)

    def attach_stage1(self, stage1_net):
        if hasattr(self.unet, "attach_stage1"):
            self.unet.attach_stage1(stage1_net)
        else:
            self.unet.stage1_net = stage1_net

    def _validate_inputs(self, x_ir, x_vis):
        if x_ir.dim() != 4 or x_vis.dim() != 4:
            raise ValueError(f"输入必须是 4D tensor，IR={tuple(x_ir.shape)}, VIS={tuple(x_vis.shape)}")
        if x_ir.size(1) != 1:
            raise ValueError(f"IR 输入必须是 [B,1,H,W]，当前 shape={tuple(x_ir.shape)}")
        if x_vis.size(1) != 3:
            raise ValueError(f"VIS 输入必须是 [B,3,H,W]，当前 shape={tuple(x_vis.shape)}")
        if x_ir.size(0) != x_vis.size(0) or x_ir.shape[-2:] != x_vis.shape[-2:]:
            raise ValueError(f"IR/VIS batch 或空间尺寸不一致：IR={tuple(x_ir.shape)}, VIS={tuple(x_vis.shape)}")

    def _stage1_m(self, x_ir, x_vis, f_init):
        stage1 = getattr(self.unet, "stage1_net", None)
        if stage1 is None:
            return None
        with torch.no_grad():
            # Stage1 输入固定为 7 通道：[IR_deg(1), VIS_deg(3), Finit_deg(3)]。
            stage1_input = torch.cat([x_ir, x_vis, f_init], dim=1)
            out = stage1(stage1_input)
            if "M" not in out:
                raise KeyError("Stage1 forward 必须返回 outputs['M']")
            return out["M"].detach()

    def forward(
        self,
        x_ir,
        x_vis,
        M=None,
        route_label=None,
        use_amp=False,
        return_dict=False,
        debug_shapes=None,
    ):
        self._validate_inputs(x_ir, x_vis)
        debug = self.debug_shapes if debug_shapes is None else bool(debug_shapes)

        # 初始 fused RGB 来自 repeat(IR) 与 RGB VIS 的平均，保证 joint state 是 1+3+3=7。
        f_init = 0.5 * (repeat_ir_to_rgb(x_ir) + x_vis)
        joint = torch.cat([x_ir, x_vis, f_init], dim=1)
        if joint.size(1) != 7:
            raise ValueError(f"joint state 必须是 7 通道，当前 shape={tuple(joint.shape)}")

        if M is None:
            M = self._stage1_m(x_ir, x_vis, f_init)

        alpha_bar = torch.cat([torch.ones(1, device=x_ir.device, dtype=x_ir.dtype), self.alpha.cumprod(dim=0)])
        x = alpha_bar[-1].pow(0.5) * joint

        if debug:
            print(f"[Stage2] IR shape: {tuple(x_ir.shape)}")
            print(f"[Stage2] VIS shape: {tuple(x_vis.shape)}")
            print(f"[Stage2] F_init shape: {tuple(f_init.shape)}")
            print(f"[Stage2] joint state shape: {tuple(joint.shape)}")
            print(f"[Stage2] M shape: {None if M is None else tuple(M.shape)}")

        last = None
        for i, step in enumerate(self.body):
            x, last = step(
                x,
                self.unet,
                alpha_bar,
                M=M,
                route_label=route_label,
                use_amp=use_amp,
                debug=debug and i == 0,
            )

        x_ir_rec, x_vis_rec, fused_rgb = split_joint_state(x)
        if debug:
            print(f"[Stage2] fused output shape: {tuple(fused_rgb.shape)}")

        if not return_dict:
            return x

        return {
            "joint": x,
            "x_ir_rec": x_ir_rec,
            "x_vis_rec": x_vis_rec,
            "fused_rgb": fused_rgb,
            "mask": last["mask"] if last is not None else None,
            "e": last["e"] if last is not None else None,
            "M": M,
            "F_init": f_init,
            "selected_expert_ids": getattr(self.unet, "last_selected_experts", None),
        }


DRFusionNoJOCNet = Net
