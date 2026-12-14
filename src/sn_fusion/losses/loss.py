import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .loss_util import weighted_loss

_reduction_modes = ["none", "mean", "sum"]


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction="none")


@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction="none")


class L1Loss(nn.Module):
    """L1 (mean absolute error) loss."""

    def __init__(self, loss_weight=1.0, reduction="mean"):
        super().__init__()
        if reduction not in _reduction_modes:
            raise ValueError(
                f"Unsupported reduction mode: {reduction}. "
                f"Supported ones are: {_reduction_modes}"
            )
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * l1_loss(
            pred, target, weight, reduction=self.reduction
        )


class EdgeLoss(nn.Module):
    """Laplacian pyramid edge loss."""

    def __init__(self, loss_weight=1.0, reduction="mean"):
        super().__init__()
        k = torch.Tensor([[0.05, 0.25, 0.4, 0.25, 0.05]])
        kernel = torch.matmul(k.t(), k).unsqueeze(0).repeat(3, 1, 1, 1)
        self.register_buffer("kernel", kernel)
        self.weight = loss_weight

    def conv_gauss(self, img):
        n_channels, _, kw, kh = self.kernel.shape
        img = F.pad(img, (kw // 2, kh // 2, kw // 2, kh // 2), mode="replicate")
        return F.conv2d(img, self.kernel, groups=n_channels)

    def laplacian_kernel(self, current):
        filtered = self.conv_gauss(current)
        down = filtered[:, :, ::2, ::2]
        new_filter = torch.zeros_like(filtered)
        new_filter[:, :, ::2, ::2] = down * 4
        filtered = self.conv_gauss(new_filter)
        return current - filtered

    def forward(self, x, y, weight=None, **kwargs):
        loss = l1_loss(self.laplacian_kernel(x), self.laplacian_kernel(y))
        return loss * self.weight


class FFTLoss(nn.Module):
    """L1 loss in the frequency domain via 2D FFT."""

    def __init__(self, loss_weight=1.0, reduction="mean"):
        super().__init__()
        if reduction not in _reduction_modes:
            raise ValueError(
                f"Unsupported reduction mode: {reduction}. "
                f"Supported ones are: {_reduction_modes}"
            )
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        pred_fft = torch.fft.fft2(pred, dim=(-2, -1))
        pred_fft = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        target_fft = torch.fft.fft2(target, dim=(-2, -1))
        target_fft = torch.stack([target_fft.real, target_fft.imag], dim=-1)
        return self.loss_weight * l1_loss(
            pred_fft, target_fft, weight, reduction=self.reduction
        )


class MSELoss(nn.Module):
    """MSE (L2) loss."""

    def __init__(self, loss_weight=1.0, reduction="mean"):
        super().__init__()
        if reduction not in _reduction_modes:
            raise ValueError(
                f"Unsupported reduction mode: {reduction}. "
                f"Supported ones are: {_reduction_modes}"
            )
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * mse_loss(
            pred, target, weight, reduction=self.reduction
        )


class PSNRLoss(nn.Module):
    """Negative PSNR loss."""

    def __init__(self, loss_weight=1.0, reduction="mean", toY=False):
        super().__init__()
        assert reduction == "mean"
        self.loss_weight = loss_weight
        self.scale = 10 / np.log(10)
        self.toY = toY
        self.coef = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
        self.first = True

    def forward(self, pred, target):
        assert len(pred.size()) == 4
        if self.toY:
            if self.first:
                self.coef = self.coef.to(pred.device)
                self.first = False

            pred = (pred * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.0
            target = (target * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.0
            pred, target = pred / 255.0, target / 255.0

        return (
            self.loss_weight
            * self.scale
            * torch.log(((pred - target) ** 2).mean(dim=(1, 2, 3)) + 1e-8).mean()
        )


class CharbonnierLoss(nn.Module):
    """Charbonnier loss (smooth L1)."""

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        return torch.mean(torch.sqrt((diff * diff) + (self.eps * self.eps)))


class MIX1Loss(nn.Module):
    def __init__(self, loss_weight=0.1):
        super().__init__()
        self.l1_loss = L1Loss()
        self.fft_loss = FFTLoss(loss_weight=loss_weight)

    def forward(self, pred, target):
        return self.l1_loss(pred, target) + self.fft_loss(pred, target)


class MIX2Loss(nn.Module):
    def __init__(self, loss_weight=(0.01, 0.05)):
        super().__init__()
        self.charbonnier_loss = CharbonnierLoss()
        self.fft_loss = FFTLoss(loss_weight=loss_weight[0])
        self.edge_loss = EdgeLoss(loss_weight=loss_weight[1])

    def forward(self, pred, target):
        return (
            self.charbonnier_loss(pred, target)
            + self.fft_loss(pred, target)
            + self.edge_loss(pred, target)
        )


class MIX3Loss(nn.Module):
    def __init__(self, loss_weight=0.01):
        super().__init__()
        self.charbonnier_loss = CharbonnierLoss()
        self.fft_loss = FFTLoss(loss_weight=loss_weight)

    def forward(self, pred, target):
        return self.charbonnier_loss(pred, target) + self.fft_loss(pred, target)
