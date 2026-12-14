import math
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def batch_conv(img, k):
    Hi, Wi = img.shape[-2:]
    Hk, Wk = k.shape[-2:]
    H = Hi + 2 * Hk - 2
    W = Wi + 2 * Wk - 2
    Ho = Hi + Hk - 1
    Wo = Wi + Wk - 1
    IMG = torch.fft.fft2(img, s=(H, W))
    K = torch.fft.fft2(k, s=(H, W))
    CONV = plural_mul(IMG, K)
    return torch.fft.ifft2(CONV)[:, :, Hk // 2 : Ho - Hk // 2, Wk // 2 : Wo - Wk // 2].real


def batch_SSIM(ori_img, detect_img):
    if ori_img.size()[0] != detect_img.size()[0]:
        raise ValueError("Batch size mismatch between ground truth and prediction")
    batchsize = ori_img.size()[0]
    ssim = 0.0
    for i in range(batchsize):
        ssim += structural_similarity(
            ori_img[i].data.cpu().numpy(),
            detect_img[i].data.cpu().numpy(),
            channel_axis=0,
            win_size=11,
            gaussian_weights=True,
            multichannel=False,
            data_range=1.0,
            K1=0.01,
            K2=0.03,
            sigma=1.5,
        )
    return ssim / batchsize


def batch_PSNR(ori_img, detect_img):
    if ori_img.shape[0] != detect_img.shape[0]:
        raise ValueError("Batch size mismatch between ground truth and prediction")
    ori_np = ori_img.data.cpu().numpy()
    detect_np = detect_img.data.cpu().numpy()
    psnr = 0.0
    batchsize = ori_np.shape[0]
    for i in range(batchsize):
        psnr += peak_signal_noise_ratio(ori_np[i], detect_np[i], data_range=1.0)
    return psnr / batchsize


def Matmul(x, p, q):
    return torch.matmul(torch.matmul(p.softmax(dim=-1), x), q.softmax(dim=-2))


def padding(scale, img):
    _, _, H, W = img.shape
    out_H = math.ceil(H / scale) * scale
    out_W = math.ceil(W / scale) * scale
    pad_H = out_H - H
    pad_W = out_W - W
    pad = (pad_W // 2, pad_W - (pad_W // 2), pad_H // 2, pad_H - (pad_H // 2))
    pad_img = F.pad(img, pad, mode="reflect")
    return pad_img, pad


def inv_padding(pad, img):
    _, _, H, W = img.shape
    return img[:, :, pad[2] : H - pad[3], pad[0] : W - pad[1]]


def plural_div(a, b):
    real = a.real * b.real + a.imag * b.imag
    norm = b.real * b.real + b.imag * b.imag
    imag = a.imag * b.real - a.real * b.imag
    return torch.complex(real, imag) / norm


def plural_mul(a, b):
    real = a.real * b.real - a.imag * b.imag
    imag = a.real * b.imag + a.imag * b.real
    return torch.complex(real, imag)


def conj(a):
    return torch.complex(a.real, -a.imag)


def modulus(a):
    return a.real * a.real + a.imag * a.imag


def pad_to(original, size):
    """Post-pad last two dimensions to target spatial size."""
    original_size = original.size()
    pad = [0, size[1] - original_size[-1], 0, size[0] - original_size[-2]]
    return F.pad(original, pad)


def fft2(signal, size=None):
    """Fast Fourier transform on the last two dimensions."""
    padded = signal if size is None else pad_to(signal, size)
    return torch.fft.fft2(padded)


def image_save(img, dirpath, name):
    topil = transforms.ToPILImage()
    img = topil(img)
    img.save(os.path.join(dirpath, name))


def load_img(filepath):
    return cv2.cvtColor(cv2.imread(filepath), cv2.COLOR_BGR2RGB)


def save_img(filepath, img):
    cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def window_partitions(x, window_size):
    """Partition (B, C, H, W) tensor into non-overlapping windows."""
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    return (
        x.permute(0, 2, 4, 1, 3, 5)
        .contiguous()
        .view(-1, C, window_size, window_size)
    )


def window_reverses(windows, window_size, H, W):
    """Reconstruct (B, C, H, W) tensor from non-overlapping windows."""
    C = windows.shape[1]
    x = windows.view(-1, H // window_size, W // window_size, C, window_size, window_size)
    return x.permute(0, 3, 1, 4, 2, 5).contiguous().view(-1, C, H, W)


def window_partitionx(x, window_size):
    """Partition tensor into windows, handling arbitrary spatial dimensions."""
    B, C, H, W = x.shape
    orig_H, orig_W = H, W

    pad_h = max(window_size - H, 0)
    pad_w = max(window_size - W, 0)
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        H, W = H + pad_h, W + pad_w

    h, w = window_size * (H // window_size), window_size * (W // window_size)
    x_main = window_partitions(x[:, :, :h, :w], window_size)
    b_main = x_main.shape[0]
    if h == H and w == W:
        return x_main, [b_main], (orig_H, orig_W, H, W)
    if h != H and w != W:
        x_r = window_partitions(x[:, :, :h, -window_size:], window_size)
        b_r = x_r.shape[0] + b_main
        x_d = window_partitions(x[:, :, -window_size:, :w], window_size)
        b_d = x_d.shape[0] + b_r
        x_dd = x[:, :, -window_size:, -window_size:]
        b_dd = x_dd.shape[0] + b_d
        return (
            torch.cat([x_main, x_r, x_d, x_dd], dim=0),
            [b_main, b_r, b_d, b_dd],
            (orig_H, orig_W, H, W),
        )
    if h == H and w != W:
        x_r = window_partitions(x[:, :, :h, -window_size:], window_size)
        b_r = x_r.shape[0] + b_main
        return torch.cat([x_main, x_r], dim=0), [b_main, b_r], (orig_H, orig_W, H, W)
    x_d = window_partitions(x[:, :, -window_size:, :w], window_size)
    b_d = x_d.shape[0] + b_main
    return torch.cat([x_main, x_d], dim=0), [b_main, b_d], (orig_H, orig_W, H, W)


def window_reversex(windows, window_size, H, W, batch_list, size_info=None):
    """Reverse window_partitionx back to full spatial dimensions."""
    if size_info is not None:
        _, _, padded_H, padded_W = size_info
        H, W = padded_H, padded_W

    h, w = window_size * (H // window_size), window_size * (W // window_size)
    x_main = window_reverses(windows[: batch_list[0], ...], window_size, h, w)
    B, C, _, _ = x_main.shape
    res = torch.zeros([B, C, H, W], device=windows.device)
    res[:, :, :h, :w] = x_main
    if h == H and w == W:
        return res
    if h != H and w != W and len(batch_list) == 4:
        x_dd = window_reverses(
            windows[batch_list[2] :, ...], window_size, window_size, window_size
        )
        res[:, :, h:, w:] = x_dd[:, :, h - H :, w - W :]
        x_r = window_reverses(
            windows[batch_list[0] : batch_list[1], ...], window_size, h, window_size
        )
        res[:, :, :h, w:] = x_r[:, :, :, w - W :]
        x_d = window_reverses(
            windows[batch_list[1] : batch_list[2], ...], window_size, window_size, w
        )
        res[:, :, h:, :w] = x_d[:, :, h - H :, :]
        return res
    if w != W and len(batch_list) == 2:
        x_r = window_reverses(
            windows[batch_list[0] : batch_list[1], ...], window_size, h, window_size
        )
        res[:, :, :h, w:] = x_r[:, :, :, w - W :]
    if h != H and len(batch_list) == 2:
        x_d = window_reverses(
            windows[batch_list[0] : batch_list[1], ...], window_size, window_size, w
        )
        res[:, :, h:, :w] = x_d[:, :, h - H :, :]
    return res


def image_align(deblurred, gt):
    """Align predicted and ground-truth images via ECC homography (RealBlur evaluation)."""
    z = deblurred
    x = gt
    zs = (np.sum(x * z) / np.sum(z * z)) * z

    warp_mode = cv2.MOTION_HOMOGRAPHY
    warp_matrix = np.eye(3, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 0)

    try:
        _, warp_matrix = cv2.findTransformECC(
            cv2.cvtColor(x, cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(zs, cv2.COLOR_RGB2GRAY),
            warp_matrix,
            warp_mode,
            criteria,
            inputMask=None,
            gaussFiltSize=5,
        )
    except cv2.error:
        pass

    target_shape = x.shape
    zr = cv2.warpPerspective(
        zs,
        warp_matrix,
        (target_shape[1], target_shape[0]),
        flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )
    cr = cv2.warpPerspective(
        np.ones_like(zs, dtype="float32"),
        warp_matrix,
        (target_shape[1], target_shape[0]),
        flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return zr * cr, x * cr, cr, warp_matrix


def realblur_psnr(image_true, image_test, image_mask, data_range=1.0):
    err = np.sum((image_true - image_test) ** 2, dtype=np.float64) / np.sum(image_mask)
    return 10 * np.log10((data_range**2) / err)


def realblur_ssim(tar_img, prd_img, cr1):
    _, ssim_map = structural_similarity(
        tar_img,
        prd_img,
        channel_axis=-1,
        gaussian_weights=True,
        use_sample_covariance=False,
        data_range=1.0,
        full=True,
    )
    ssim_map = ssim_map * cr1
    r = int(3.5 * 1.5 + 0.5)
    win_size = 2 * r + 1
    pad = (win_size - 1) // 2
    ssim = ssim_map[pad:-pad, pad:-pad, :]
    crop_cr1 = cr1[pad:-pad, pad:-pad, :]
    ssim = ssim.sum(axis=0).sum(axis=0) / crop_cr1.sum(axis=0).sum(axis=0)
    return np.mean(ssim)


def realblur_cal(prd_img, tar_img):
    """Compute aligned PSNR and SSIM for CHW tensors in [0, 1]."""
    prd_np = np.transpose(prd_img.cpu().numpy(), (1, 2, 0))
    tar_np = np.transpose(tar_img.cpu().numpy(), (1, 2, 0))
    prd_np, tar_np, cr1, _ = image_align(prd_np, tar_np)
    psnr = realblur_psnr(tar_np, prd_np, cr1, data_range=1.0)
    ssim = realblur_ssim(tar_np, prd_np, cr1)
    return psnr, ssim
