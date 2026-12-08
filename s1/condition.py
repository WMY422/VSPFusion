import torch
import torch.nn.functional as F


def repeat_ir_to_rgb(ir):
    if ir.size(1) == 3:
        return ir
    if ir.size(1) == 1:
        return ir.repeat(1, 3, 1, 1)
    raise ValueError(f"IR 输入只支持 1 或 3 通道，当前 shape={tuple(ir.shape)}")


def infer_stage1_mode_from_checkpoint(ckpt):
    extra = ckpt.get("extra", {}) if isinstance(ckpt, dict) else {}
    mode = extra.get("stage1_mode", "")
    input_channels = extra.get("input_channels", extra.get("stage1_input_channels", None))
    if mode == "single_image" or int(input_channels or 0) == 3:
        return "single_image", 3
    if mode in ("legacy7ch", "paired7ch") or int(input_channels or 0) == 7:
        return "legacy7ch", 7
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    weight = state.get("patch_embed.proj.weight", None)
    if torch.is_tensor(weight) and weight.dim() == 4:
        in_ch = int(weight.shape[1])
        return ("single_image" if in_ch == 3 else "legacy7ch"), in_ch
    return "single_image", 3


def build_single_image_stage1_condition(stage1, ir, vi, target_size=None, return_parts=False):
    if vi.size(1) != 3:
        raise ValueError(f"VIS 输入必须是 3 通道，当前 shape={tuple(vi.shape)}")
    ir_rgb = repeat_ir_to_rgb(ir)
    with torch.no_grad():
        m_vi_all = stage1(vi)["M"]
        m_ir_all = stage1(ir_rgb)["M"]
    if m_vi_all.size(1) != 10 or m_ir_all.size(1) != 10:
        raise ValueError(f"StageI single_image 必须输出 10 通道 M，M_vi={tuple(m_vi_all.shape)}, M_ir={tuple(m_ir_all.shape)}")
    if target_size is not None:
        m_vi_all = F.interpolate(m_vi_all, size=target_size, mode="bilinear", align_corners=False)
        m_ir_all = F.interpolate(m_ir_all, size=target_size, mode="bilinear", align_corners=False)
    m = torch.zeros_like(m_vi_all)
    m[:, 0:7] = m_vi_all[:, 0:7]
    m[:, 7:10] = m_ir_all[:, 7:10]
    if m.size(1) != 10:
        raise RuntimeError(f"merged StageI M 必须是 [B,10,h,w]，当前 shape={tuple(m.shape)}")
    if return_parts:
        return m, m_vi_all, m_ir_all
    return m


def build_legacy7ch_stage1_condition(stage1, ir, vi, target_size=None):
    if vi.size(1) != 3:
        raise ValueError(f"VIS 输入必须是 3 通道，当前 shape={tuple(vi.shape)}")
    f_init = 0.5 * (repeat_ir_to_rgb(ir) + vi)
    stage1_input = torch.cat([ir[:, :1], vi, f_init], dim=1)
    with torch.no_grad():
        m = stage1(stage1_input)["M"]
    if target_size is not None:
        m = F.interpolate(m, size=target_size, mode="bilinear", align_corners=False)
    if m.size(1) != 10:
        raise RuntimeError(f"legacy StageI M 必须是 [B,10,h,w]，当前 shape={tuple(m.shape)}")
    return m


def build_stage1_condition(stage1, ir, vi, stage1_mode="auto", target_size=None):
    mode = stage1_mode
    if mode == "auto":
        mode = "single_image" if getattr(stage1, "in_ch", 3) == 3 else "legacy7ch"
    if mode == "single_image":
        return build_single_image_stage1_condition(stage1, ir, vi, target_size=target_size)
    if mode == "legacy7ch":
        return build_legacy7ch_stage1_condition(stage1, ir, vi, target_size=target_size)
    raise ValueError(f"未知 stage1_mode={stage1_mode}，应为 auto/single_image/legacy7ch")
