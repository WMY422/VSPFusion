import torch
from torch import nn
import torch.nn.functional as F

from torchvision.utils import save_image
# ============================================================
# Basic tensor utilities
# ============================================================

def to_3d(x):
    # [B, C, H, W] -> [B, H*W, C]
    b, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)


def to_4d(x, h, w):
    # [B, H*W, C] -> [B, C, H, W]
    b, n, c = x.shape
    return x.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()


class WithBiasLayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = WithBiasLayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


# ============================================================
# Restormer-style blocks
# ============================================================

class Attention(nn.Module):
    """
    Restormer-style channel attention.
    Uses explicit bmm to avoid unstable 4D matmul on some CUDA/Windows setups.
    """

    def __init__(self, dim, num_heads=4, bias=False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3,
            dim * 3,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        hw = h * w
        heads = self.num_heads
        d = c // heads

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.contiguous().view(b, heads, d, hw)
        k = k.contiguous().view(b, heads, d, hw)
        v = v.contiguous().view(b, heads, d, hw)

        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)

        q = q.contiguous().view(b * heads, d, hw)
        k = k.contiguous().view(b * heads, d, hw)
        v = v.contiguous().view(b * heads, d, hw)

        attn = torch.bmm(q, k.transpose(1, 2).contiguous())

        temp = self.temperature.contiguous().view(1, heads, 1, 1)
        temp = temp.expand(b, -1, -1, -1).contiguous().view(b * heads, 1, 1)

        attn = (attn * temp).softmax(dim=-1)

        out = torch.bmm(attn, v)
        out = out.contiguous().view(b, heads, d, h, w)
        out = out.contiguous().view(b, c, h, w)

        return self.project_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.0, bias=False):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden * 2,
            hidden * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, ffn_expansion_factor=2.0, bias=False):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = Attention(dim, num_heads=num_heads, bias=bias)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = FeedForward(dim, ffn_expansion_factor=ffn_expansion_factor, bias=bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_ch=3, dim=64, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


# ============================================================
# Two semantic branches:
# F_con: degradation-irrelevant content feature
# F_deg: degradation-related feature
# ============================================================

class DegradationIrrelevantBranch(nn.Module):
    """
    Replaces the original 'base' branch.

    It learns the relatively stable content structure that should remain after
    removing degradation.
    """

    def __init__(self, dim=64, num_blocks=2, heads=4):
        super().__init__()
        self.body = nn.Sequential(
            *[
                TransformerBlock(
                    dim=dim,
                    num_heads=heads,
                    ffn_expansion_factor=2.0,
                    bias=False,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x):
        return self.body(x)


class InvertedResidualBlock(nn.Module):
    def __init__(self, inp, oup, expand_ratio=2):
        super().__init__()
        hidden_dim = int(inp * expand_ratio)

        self.body = nn.Sequential(
            nn.Conv2d(inp, hidden_dim, kernel_size=1, bias=False),
            nn.ReLU6(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, groups=hidden_dim, bias=False),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, oup, kernel_size=1, bias=False),
        )

    def forward(self, x):
        return self.body(x)


class DegradationNode(nn.Module):
    """
    Degradation feature branch.
    degradation-related branch.

    It does not create another base/detail split in the whole architecture.
    It only serves as the internal nonlinear transform of F_deg.
    """

    def __init__(self, half_ch=32):
        super().__init__()
        self.theta_phi = InvertedResidualBlock(half_ch, half_ch, expand_ratio=2)
        self.theta_rho = InvertedResidualBlock(half_ch, half_ch, expand_ratio=2)
        self.theta_eta = InvertedResidualBlock(half_ch, half_ch, expand_ratio=2)
        self.shuffle = nn.Conv2d(half_ch * 2, half_ch * 2, kernel_size=1, bias=True)

    def split(self, x):
        c = x.shape[1]
        return x[:, :c // 2], x[:, c // 2:]

    def forward(self, z1, z2):
        z1, z2 = self.split(self.shuffle(torch.cat([z1, z2], dim=1)))
        z2 = z2 + self.theta_phi(z1)
        scale = torch.clamp(self.theta_rho(z2), min=-5.0, max=5.0)
        z1 = z1 * torch.exp(scale) + self.theta_eta(z2)
        return z1, z2


class DegradationRelatedBranch(nn.Module):
    """
    Replaces the original 'detail' branch.

    It learns the degradation-related component F_deg.
    """

    def __init__(self, dim=64, num_layers=3):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("DegradationRelatedBranch requires even dim.")
        half = dim // 2
        self.layers = nn.ModuleList([DegradationNode(half) for _ in range(num_layers)])

    def forward(self, x):
        z1 = x[:, :x.shape[1] // 2]
        z2 = x[:, x.shape[1] // 2:]

        for layer in self.layers:
            z1, z2 = layer(z1, z2)

        return torch.cat([z1, z2], dim=1)


# ============================================================
# Decoders
# ============================================================

class SingleFeatureDecoder(nn.Module):
    """
    Decoder for clean reconstruction:
        F_con -> clean_hat

    Residual mode:
        clean_hat = sigmoid(delta + ref)

    Here ref is usually finit_deg. This helps preserve spatial structure and
    color while allowing the network to learn a degradation-removal residual.
    """

    def __init__(self, in_ch=64, out_ch=3, dim=64, num_blocks=3, heads=4):
        super().__init__()

        self.reduce = nn.Conv2d(in_ch, dim, kernel_size=1, bias=False) if in_ch != dim else nn.Identity()

        self.body = nn.Sequential(
            *[
                TransformerBlock(
                    dim=dim,
                    num_heads=heads,
                    ffn_expansion_factor=2.0,
                    bias=False,
                )
                for _ in range(num_blocks)
            ]
        )

        self.output = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(dim // 2, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, feat, ref=None):
        h = self.reduce(feat)
        h = self.body(h)
        delta = self.output(h)

        if ref is not None:
            return torch.sigmoid(delta + ref)

        return torch.sigmoid(delta)


class PairFeatureDecoder(nn.Module):
    """
    Decoder for degraded reconstruction:
        F_con + F_deg -> deg_hat

    Residual decoder prediction:
        concat two semantic branches -> reduce channel -> transformer -> output.
    """

    def __init__(self, in_ch=128, out_ch=3, dim=64, num_blocks=3, heads=4):
        super().__init__()

        self.reduce = nn.Conv2d(in_ch, dim, kernel_size=1, bias=False)

        self.body = nn.Sequential(
            *[
                TransformerBlock(
                    dim=dim,
                    num_heads=heads,
                    ffn_expansion_factor=2.0,
                    bias=False,
                )
                for _ in range(num_blocks)
            ]
        )

        self.output = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(dim // 2, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, f_con, f_deg, ref=None):
        h = torch.cat([f_con, f_deg], dim=1)
        h = self.reduce(h)
        h = self.body(h)
        delta = self.output(h)

        if ref is not None:
            return torch.sigmoid(delta + ref)

        return torch.sigmoid(delta)


class DegradationResidualDecoder(nn.Module):
    """
    Optional decoder:
        F_deg -> deg_res_hat

    deg_res_hat can be supervised by:
        deg_res_gt = finit_deg - finit_clean

    This is not required by the existing loss, but it gives F_deg a direct
    image-space degradation meaning if you enable residual loss.
    """

    def __init__(self, in_ch=64, dim=64, num_blocks=2, heads=4):
        super().__init__()

        self.reduce = nn.Conv2d(in_ch, dim, kernel_size=1, bias=False) if in_ch != dim else nn.Identity()

        self.body = nn.Sequential(
            *[
                TransformerBlock(
                    dim=dim,
                    num_heads=heads,
                    ffn_expansion_factor=2.0,
                    bias=False,
                )
                for _ in range(num_blocks)
            ]
        )

        self.output = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(dim // 2, 3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, f_deg):
        h = self.reduce(f_deg)
        h = self.body(h)
        return self.output(h)


# ============================================================
# Stage1Net
# ============================================================

class Stage1Net(nn.Module):
    """
    Stage-I degradation decomposition network.

    The architecture separates image features into:

        shared full-resolution encoder
            -> F_con: degradation-irrelevant branch
            -> F_deg: degradation-related branch

    Existing training code remains compatible:
        outputs["clean_hat"]
        outputs["deg_hat"]
        outputs["M"]
        outputs["F_con"]
        outputs["F_deg"]
    """

    def __init__(
        self,
        in_ch=7,
        in_channels=None,
        k=10,
        base=32,        # kept for compatibility; not used
        feat_ch=128,    # kept for compatibility; not used
        dim=64,
        num_blocks=4,
        heads=4,
        field_down=4,
    ):
        super().__init__()

        if in_channels is not None:
            in_ch = in_channels
        self.in_ch = int(in_ch)
        self.k = int(k)
        self.dim = int(dim)
        self.field_down = int(field_down)

        # Shared full-resolution encoder.
        # 默认输入为 7 通道：[IR_deg(1), VIS_deg(3), Finit_deg(3)]，
        # 这样 M 分支能直接看到模态特异退化，不再只依赖平均后的 finit_deg。
        self.patch_embed = OverlapPatchEmbed(in_ch=self.in_ch, dim=dim, bias=False)

        self.shared_encoder = nn.Sequential(
            *[
                TransformerBlock(
                    dim=dim,
                    num_heads=heads,
                    ffn_expansion_factor=2.0,
                    bias=False,
                )
                for _ in range(num_blocks)
            ]
        )

        # Separate content and degradation feature branches.
        self.content_branch = DegradationIrrelevantBranch(
            dim=dim,
            num_blocks=2,
            heads=heads,
        )

        self.deg_branch = DegradationRelatedBranch(
            dim=dim,
            num_layers=3,
        )

        # Decoders
        self.clean_decoder = SingleFeatureDecoder(
            in_ch=dim,
            out_ch=3,
            dim=dim,
            num_blocks=3,
            heads=heads,
        )

        self.deg_decoder = PairFeatureDecoder(
            in_ch=dim * 2,
            out_ch=3,
            dim=dim,
            num_blocks=3,
            heads=heads,
        )

        # Optional direct degradation residual decoder
        self.deg_res_decoder = DegradationResidualDecoder(
            in_ch=dim,
            dim=dim,
            num_blocks=2,
            heads=heads,
        )

        # Predict degradation field from F_deg
        self.field_head = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim // 2, k, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def encode(self, x):
        feat = self.patch_embed(x)
        shared = self.shared_encoder(feat)

        f_con = self.content_branch(shared)
        f_deg = self.deg_branch(shared)

        return f_con, f_deg

    def decode_clean(self, f_con, ref=None):
        return self.clean_decoder(f_con, ref=ref)

    def decode_degraded(self, f_con, f_deg, ref=None):
        return self.deg_decoder(f_con, f_deg, ref=ref)

    def decode_degradation_residual(self, f_deg):
        return self.deg_res_decoder(f_deg)

    def _fusion_ref(self, x):
        # clean_hat/deg_hat 仍然是 RGB 伪融合图空间的 3 通道输出。
        # 7 通道输入时，最后 3 个通道就是原始 finit_deg，用它作为 residual ref。
        if x.size(1) == 7:
            return x[:, 4:7]
        if x.size(1) == 3:
            return x
        raise ValueError(f"Stage1Net 只支持 3 通道 finit_deg 或 7 通道 stage1_input，当前输入为 {x.size(1)} 通道")

    def forward(self, x):
        if x.size(1) != self.in_ch:
            raise ValueError(f"Stage1Net 初始化 in_ch={self.in_ch}，但收到输入 {tuple(x.shape)}")
        f_con, f_deg = self.encode(x)

        # clean_hat should remove degradation from finit_deg.
        # Residual decoding helps avoid blurry/color-shifted reconstructions.
        clean_hat = self.decode_clean(f_con, ref=self._fusion_ref(x))

        # deg_hat should reconstruct the degraded pseudo-fusion image.
        # Do not use ref=x here, otherwise deg_hat can become a trivial identity path.
        deg_hat = self.decode_degraded(f_con, f_deg, ref=None)
        # save_image(clean_hat, "clean_hat.png")
        # save_image(deg_hat, "deg_hat.png")  
        # Optional degradation residual proxy:
        # deg_res_hat can be supervised with finit_deg - finit_clean.
        deg_res_hat = self.decode_degradation_residual(f_deg)
        # save_image(deg_res_hat, "deg_res_hat.png")
        m_full = self.field_head(f_deg)

        h, w = x.shape[-2:]
        out_h = max(1, h // self.field_down)
        out_w = max(1, w // self.field_down)
        m = F.interpolate(m_full, size=(out_h, out_w), mode="bilinear", align_corners=False)

        return {
            "clean_hat": clean_hat,
            "deg_hat": deg_hat,
            "deg_res_hat": deg_res_hat,
            "M": m,
            "M_full": m_full,
            "F_con": f_con,
            "F_deg": f_deg,
        }
