# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Convolution modules."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

__all__ = (
    "CBAM",
    "FGCBAM",
    "FGSpatialAttention",
    "ChannelAttention",
    "Concat",
    "Conv",
    "Conv2",
    "ConvTranspose",
    "DWConv",
    "DWConvTranspose2d",
    "Focus",
    "GhostConv",
    "Index",
    "LightConv",
    "RepConv",
    "SpatialAttention",
    "ECA",        # added
    "SimAM",      # added
    "CoordAtt",   # added
)


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution module with batch normalization and activation.

    Attributes:
        conv (nn.Conv2d): Convolutional layer.
        bn (nn.BatchNorm2d): Batch normalization layer.
        act (nn.Module): Activation function layer.
        default_act (nn.Module): Default activation function (SiLU).
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Apply convolution and activation without batch normalization.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv(x))


class Conv2(Conv):
    """Simplified RepConv module with Conv fusing.

    Attributes:
        conv (nn.Conv2d): Main 3x3 convolutional layer.
        cv2 (nn.Conv2d): Additional 1x1 convolutional layer.
        bn (nn.BatchNorm2d): Batch normalization layer.
        act (nn.Module): Activation function layer.
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv2 layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__(c1, c2, k, s, p, g=g, d=d, act=act)
        self.cv2 = nn.Conv2d(c1, c2, 1, s, autopad(1, p, d), groups=g, dilation=d, bias=False)  # add 1x1 conv

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x) + self.cv2(x)))

    def forward_fuse(self, x):
        """Apply fused convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x)))

    def fuse_convs(self):
        """Fuse parallel convolutions."""
        w = torch.zeros_like(self.conv.weight.data)
        i = [x // 2 for x in w.shape[2:]]
        w[:, :, i[0] : i[0] + 1, i[1] : i[1] + 1] = self.cv2.weight.data.clone()
        self.conv.weight.data += w
        self.__delattr__("cv2")
        self.forward = self.forward_fuse


class LightConv(nn.Module):
    """Light convolution module with 1x1 and depthwise convolutions.

    This implementation is based on the PaddleDetection HGNetV2 backbone.

    Attributes:
        conv1 (Conv): 1x1 convolution layer.
        conv2 (DWConv): Depthwise convolution layer.
    """

    def __init__(self, c1, c2, k=1, act=nn.ReLU()):
        """Initialize LightConv layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size for depthwise convolution.
            act (nn.Module): Activation function.
        """
        super().__init__()
        self.conv1 = Conv(c1, c2, 1, act=False)
        self.conv2 = DWConv(c2, c2, k, act=act)

    def forward(self, x):
        """Apply 2 convolutions to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.conv2(self.conv1(x))


class DWConv(Conv):
    """Depth-wise convolution module."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        """Initialize depth-wise convolution with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.ConvTranspose2d):
    """Depth-wise transpose convolution module."""

    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):
        """Initialize depth-wise transpose convolution with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p1 (int): Padding.
            p2 (int): Output padding.
        """
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class ConvTranspose(nn.Module):
    """Convolution transpose module with optional batch normalization and activation.

    Attributes:
        conv_transpose (nn.ConvTranspose2d): Transposed convolution layer.
        bn (nn.BatchNorm2d | nn.Identity): Batch normalization layer.
        act (nn.Module): Activation function layer.
        default_act (nn.Module): Default activation function (SiLU).
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=2, s=2, p=0, bn=True, act=True):
        """Initialize ConvTranspose layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int): Padding.
            bn (bool): Use batch normalization.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(c1, c2, k, s, p, bias=not bn)
        self.bn = nn.BatchNorm2d(c2) if bn else nn.Identity()
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply transposed convolution, batch normalization and activation to input.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv_transpose(x)))

    def forward_fuse(self, x):
        """Apply convolution transpose and activation to input.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv_transpose(x))


class Focus(nn.Module):
    """Focus module for concentrating feature information.

    Slices input tensor into 4 parts and concatenates them in the channel dimension.

    Attributes:
        conv (Conv): Convolution layer.
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        """Initialize Focus module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)
        # self.contract = Contract(gain=2)

    def forward(self, x):
        """Apply Focus operation and convolution to input tensor.

        Input shape is (B, C, H, W) and output shape is (B, c2, H/2, W/2).

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1))
        # return self.conv(self.contract(x))


class GhostConv(nn.Module):
    """Ghost Convolution module.

    Generates more features with fewer parameters by using cheap operations.

    Attributes:
        cv1 (Conv): Primary convolution.
        cv2 (Conv): Cheap operation convolution.

    References:
        https://github.com/huawei-noah/Efficient-AI-Backbones
    """

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        """Initialize Ghost Convolution module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            g (int): Groups.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        c_ = c2 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x):
        """Apply Ghost Convolution to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor with concatenated features.
        """
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class RepConv(nn.Module):
    """RepConv module with training and deploy modes.

    This module is used in RT-DETR and can fuse convolutions during inference for efficiency.

    Attributes:
        conv1 (Conv): 3x3 convolution.
        conv2 (Conv): 1x1 convolution.
        bn (nn.BatchNorm2d, optional): Batch normalization for identity branch.
        act (nn.Module): Activation function.
        default_act (nn.Module): Default activation function (SiLU).

    References:
        https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True, bn=False, deploy=False):
        """Initialize RepConv module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
            bn (bool): Use batch normalization for identity branch.
            deploy (bool): Deploy mode for inference.
        """
        super().__init__()
        assert k == 3 and p == 1
        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        self.bn = nn.BatchNorm2d(num_features=c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)

    def forward_fuse(self, x):
        """Forward pass for deploy mode.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv(x))

    def forward(self, x):
        """Forward pass for training mode.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)

    def get_equivalent_kernel_bias(self):
        """Calculate equivalent kernel and bias by fusing convolutions.

        Returns:
            (torch.Tensor): Equivalent kernel
            (torch.Tensor): Equivalent bias
        """
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        """Pad a 1x1 kernel to 3x3 size.

        Args:
            kernel1x1 (torch.Tensor): 1x1 convolution kernel.

        Returns:
            (torch.Tensor): Padded 3x3 kernel.
        """
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        """Fuse batch normalization with convolution weights.

        Args:
            branch (Conv | nn.BatchNorm2d | None): Branch to fuse.

        Returns:
            kernel (torch.Tensor): Fused kernel.
            bias (torch.Tensor): Fused bias.
        """
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, "id_tensor"):
                input_dim = self.c1 // self.g
                kernel_value = np.zeros((self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        """Fuse convolutions for inference by creating a single equivalent convolution."""
        if hasattr(self, "conv"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            in_channels=self.conv1.conv.in_channels,
            out_channels=self.conv1.conv.out_channels,
            kernel_size=self.conv1.conv.kernel_size,
            stride=self.conv1.conv.stride,
            padding=self.conv1.conv.padding,
            dilation=self.conv1.conv.dilation,
            groups=self.conv1.conv.groups,
            bias=True,
        ).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        if hasattr(self, "nm"):
            self.__delattr__("nm")
        if hasattr(self, "bn"):
            self.__delattr__("bn")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")


class ChannelAttention(nn.Module):
    """Original CBAM Channel Attention.
    avg pool + max pool + shared MLP + sigmoid
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        assert reduction > 0, "reduction must be greater than 0"

        hidden_channels = max(1, channels // reduction)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # shared MLP
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=False),
        )
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attn = self.act(avg_out + max_out)
        return x * attn


class SpatialAttention(nn.Module):
    """Original CBAM Spatial Attention.
    channel-wise avg + max -> conv -> sigmoid
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        assert kernel_size in {3, 7}, "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.act(self.conv(torch.cat([avg_out, max_out], dim=1)))
        # save the CBAM spatial attention map (only when visualizing; avoids deepcopy/EMA errors)
        if getattr(self, "_save_maps", False):
            self.last_attn = attn
            if attn.requires_grad:
                attn.retain_grad()
        return x * attn

class CBAM(nn.Module):
    """Original CBAM block."""

    def __init__(self, c1: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(c1, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class FGSpatialAttention(nn.Module):
    """
    FG spatial attention:
    - detail branch: DW 3x3 -> DW 1x5 -> DW 5x1
    - context branch: DW 3x3 with dilation
    - alpha: constrained learnable mix ratio for detail/context
    - gamma: constrained learnable residual strength

    Notes:
        1) If only one branch is enabled, alpha is ignored automatically.
        2) YAML keeps the old style:
           FGCBAM, [reduction, gamma_init, dilation, use_detail, use_context, use_residual]
        3) alpha/gamma can be overridden externally by script.
    """

    def __init__(
        self,
        lambda_init: float = 0.2,   # keep old arg position for YAML compatibility; used as gamma init
        dilation: int = 2,
        use_detail: bool = False,
        use_context: bool = False,
        use_residual: bool = False,
        alpha_init: float = 0.5,
        alpha_min: float = 0.35,
        alpha_max: float = 0.75,
        gamma_max: float = 0.30,
    ) -> None:
        super().__init__()
        assert dilation >= 1, "dilation must be >= 1"
        assert 0.0 < alpha_min < alpha_max < 1.0, "alpha range must satisfy 0 < alpha_min < alpha_max < 1"
        assert gamma_max > 0.0, "gamma_max must be > 0"

        self.use_detail = use_detail
        self.use_context = use_context
        self.use_residual = use_residual

        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.gamma_max = float(gamma_max)

        # If both branches are off, spatial path is identity.
        self.identity_mode = not (self.use_detail or self.use_context)
        if self.identity_mode:
            return

        # ----- detail branch -----
        # Use slightly longer strip kernels than current 1x3 / 3x1
        # to better connect thin and elongated seedling structures.
        if self.use_detail:
            self.detail_dw = nn.Conv2d(2, 2, kernel_size=3, padding=1, groups=2, bias=False)
            self.detail_h = nn.Conv2d(2, 2, kernel_size=(1, 9), padding=(0, 4), groups=2, bias=False)
            self.detail_w = nn.Conv2d(2, 2, kernel_size=(9, 1), padding=(4, 0), groups=2, bias=False)

        # ----- context branch -----
        # Lightweight depthwise dilated conv.
        if self.use_context:
            self.context = nn.Conv2d(
                2,
                2,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                groups=2,
                bias=False,
            )

        # If both branches exist, use weighted sum (alpha) before fuse.
        # If only one branch exists, directly use that branch output.
        self.fuse = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        self.act = nn.Sigmoid()

        # ----- alpha parameter -----
        # alpha only matters when both detail and context are enabled.
        if self.use_detail and self.use_context:
            self.alpha_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.set_alpha(alpha_init)

        # ----- gamma parameter -----
        # gamma only matters when residual mode is enabled.
        if self.use_residual:
            self.gamma_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.set_gamma(lambda_init)

    @staticmethod
    def _safe_logit(x: float) -> float:
        x = min(max(float(x), 1e-4), 1.0 - 1e-4)
        return math.log(x / (1.0 - x))

    def set_alpha(self, alpha: float) -> None:
        """Set alpha from external script. Effective only when both branches are enabled."""
        if not hasattr(self, "alpha_raw"):
            return
        alpha = float(alpha)
        alpha = min(max(alpha, self.alpha_min), self.alpha_max)
        unit_alpha = (alpha - self.alpha_min) / (self.alpha_max - self.alpha_min)
        raw = self._safe_logit(unit_alpha)
        with torch.no_grad():
            self.alpha_raw.fill_(raw)

    def set_gamma(self, gamma: float) -> None:
        """Set gamma from external script. Effective only in residual mode."""
        if not hasattr(self, "gamma_raw"):
            return
        gamma = float(gamma)
        gamma = min(max(gamma, 0.0), self.gamma_max)
        unit_gamma = gamma / self.gamma_max
        raw = self._safe_logit(unit_gamma)
        with torch.no_grad():
            self.gamma_raw.fill_(raw)

    def get_alpha(self):
        """Return current alpha tensor, or None if alpha is inactive."""
        if not hasattr(self, "alpha_raw"):
            return None
        return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(self.alpha_raw)

    def get_gamma(self):
        """Return current gamma tensor, or None if gamma is inactive."""
        if not hasattr(self, "gamma_raw"):
            return None
        return self.gamma_max * torch.sigmoid(self.gamma_raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.identity_mode:
            return x

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        s = torch.cat([avg_out, max_out], dim=1)

        detail = None
        context = None

        if self.use_detail:
            detail = self.detail_w(self.detail_h(self.detail_dw(s)))

        if self.use_context:
            context = self.context(s)

        if self.use_detail and self.use_context:
            alpha = self.get_alpha()
            mixed = alpha * detail + (1.0 - alpha) * context
        elif self.use_detail:
            mixed = detail
        else:
            mixed = context

        attn = self.act(self.fuse(mixed))

        # =========================
        # save intermediate maps (only when visualization is explicitly enabled;
        # off by default during training to avoid GPU-memory leaks and EMA/deepcopy/save
        # errors caused by retain_grad / holding intermediate tensors).
        # In a plotting script, set m._save_maps = True on each FGSpatialAttention and run one forward.
        # =========================
        _save = getattr(self, "_save_maps", False)
        if _save:
            self.last_detail = detail
            self.last_context = context
            self.last_mixed = mixed
            self.last_attn = attn
            self.last_alpha = self.get_alpha() if (self.use_detail and self.use_context) else None
            for t in [detail, context, mixed, attn]:
                if t is not None and t.requires_grad:
                    t.retain_grad()

        if self.use_residual:
            gamma = self.get_gamma()
            gate = 1.0 + gamma * attn
            if _save:
                self.last_gamma = gamma
                self.last_gate = gate
                if gate.requires_grad:
                    gate.retain_grad()
            return x * gate
        else:
            if _save:
                self.last_gamma = None
                self.last_gate = attn
            return x * attn

class FGCBAM(nn.Module):
    """
    Keep original channel attention, replace spatial attention with FGSpatialAttention.

    YAML usage stays unchanged:
        - [-1, 1, FGCBAM, [16, 0.2, 2, True, False, True]]

    Args mapping:
        reduction    -> 16
        lambda_init  -> gamma_init
        dilation     -> 2
        use_detail   -> True
        use_context  -> False
        use_residual -> True
    """

    def __init__(
        self,
        c1: int,
        reduction: int = 16,
        lambda_init: float = 0.2,
        dilation: int = 2,
        use_detail: bool = False,
        use_context: bool = False,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(c1, reduction)
        self.spatial_attention = FGSpatialAttention(
            lambda_init=lambda_init,
            dilation=dilation,
            use_detail=use_detail,
            use_context=use_context,
            use_residual=use_residual,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class Concat(nn.Module):
    """Concatenate a list of tensors along specified dimension.

    Attributes:
        d (int): Dimension along which to concatenate tensors.
    """

    def __init__(self, dimension=1):
        """Initialize Concat module.

        Args:
            dimension (int): Dimension along which to concatenate tensors.
        """
        super().__init__()
        self.d = dimension

    def forward(self, x: list[torch.Tensor]):
        """Concatenate input tensors along specified dimension.

        Args:
            x (list[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Concatenated tensor.
        """
        return torch.cat(x, self.d)


class Index(nn.Module):
    """Returns a particular index of the input.

    Attributes:
        index (int): Index to select from input.
    """

    def __init__(self, index=0):
        """Initialize Index module.

        Args:
            index (int): Index to select from input.
        """
        super().__init__()
        self.index = index

    def forward(self, x: list[torch.Tensor]):
        """Select and return a particular index from input.

        Args:
            x (list[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Selected tensor.
        """
        return x[self.index]

# =====================================================================
# ECA - Efficient Channel Attention (ECA-Net, CVPR 2020)
# Paper: https://arxiv.org/abs/1910.03151
# Idea: replace the FC layers with a 1D conv for channel attention, avoiding dimensionality reduction
# =====================================================================
class ECA(nn.Module):
    """Efficient Channel Attention.

    Captures local cross-channel interaction with an adaptively-sized 1D conv,
    avoiding the information loss from reduction in SE/CBAM.

    Args:
        c1 (int): number of input channels (also equals output channels; attention does not change channels).
        k_size (int | None): 1D conv kernel size.
            - if None, computed adaptively from the channel count (recommended).
            - if set manually, must be odd.
    """

    def __init__(self, c1: int, k_size: int | None = None):
        super().__init__()
        # adaptive kernel size: t = log2(C) / gamma + b / gamma
        if k_size is None:
            t = int(abs(math.log2(c1) + 1) / 2)
            k_size = t if t % 2 else t + 1          # ensure odd
            k_size = max(k_size, 3)                  # minimum 3

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size,
                              padding=k_size // 2, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        y = self.avg_pool(x)                          # (B, C, 1, 1)
        y = y.squeeze(-1).transpose(-1, -2)           # (B, 1, C)
        y = self.conv(y)                              # (B, 1, C)
        y = y.transpose(-1, -2).unsqueeze(-1)         # (B, C, 1, 1)
        y = self.act(y)
        return x * y.expand_as(x)


# =====================================================================
# SimAM - Simple, Parameter-Free Attention Module (ICML 2021)
# Paper: https://proceedings.mlr.press/v139/yang21o.html
# Idea: no learnable parameters; derive 3D attention weights from an energy function
# =====================================================================
class SimAM(nn.Module):
    """SimAM: Simple, Parameter-Free Attention Module.

    No learnable parameters at all; based on an energy function from neuroscience:
    for each neuron, compute its difference-energy against other neurons in the same
    channel; the larger the difference, the more important the neuron.

    Args:
        c1 (int): number of input channels (for interface consistency only; unused internally).
        e_lambda (float): smoothing factor to avoid division by zero. Default 1e-4.
    """

    def __init__(self, c1: int = None, e_lambda: float = 1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        b, c, h, w = x.size()
        n = h * w - 1                                 # number of spatial pixels - 1

        # channel mean
        x_minus_mu_sq = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        # channel variance (unbiased)
        var = x_minus_mu_sq.sum(dim=[2, 3], keepdim=True) / n
        # energy: e_t = (x - mu)^2 / (4 * (var + lambda)) + 0.5
        e_t = x_minus_mu_sq / (4 * (var + self.e_lambda)) + 0.5
        # attention weight = sigmoid(energy); larger energy -> sigmoid closer to 1
        return x * torch.sigmoid(e_t)


# =====================================================================
# Coordinate Attention (CA) (CVPR 2021)
# Paper: https://arxiv.org/abs/2103.02907
# Idea: pool separately along H and W to preserve precise positional information
# =====================================================================
class CoordAtt(nn.Module):
    """Coordinate Attention Module.

    Decomposes channel attention into two 1D feature-encoding processes:
    - aggregate along width  -> encode horizontal positional information
    - aggregate along height -> encode vertical positional information
    producing a direction-aware, position-sensitive attention map.

    Args:
        c1 (int): number of input channels.
        reduction (int): channel reduction ratio for the middle layer. Default 32.
    """

    def __init__(self, c1: int, reduction: int = 32):
        super().__init__()
        mid = max(8, c1 // reduction)                 # middle channels, minimum 8

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1)) # (B, C, H, 1)
        self.pool_w = nn.AdaptiveAvgPool2d((1, None)) # (B, C, 1, W)

        self.conv1 = nn.Conv2d(c1, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU(inplace=True)              # use SiLU to match YOLO

        self.conv_h = nn.Conv2d(mid, c1, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mid, c1, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()

        # pool along H and W separately
        x_h = self.pool_h(x)                          # (B, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)     # (B, C, W, 1)

        # concatenate, then shared compression
        y = torch.cat([x_h, x_w], dim=2)              # (B, C, H+W, 1)
        y = self.act(self.bn1(self.conv1(y)))          # (B, mid, H+W, 1)

        # split back into H and W
        x_h, x_w = torch.split(y, [h, w], dim=2)      # each (B, mid, ?, 1)
        x_w = x_w.permute(0, 1, 3, 2)                 # (B, mid, 1, W)

        # generate attention separately
        a_h = torch.sigmoid(self.conv_h(x_h))         # (B, C, H, 1)
        a_w = torch.sigmoid(self.conv_w(x_w))         # (B, C, 1, W)

        return x * a_h * a_w                           # broadcast multiply