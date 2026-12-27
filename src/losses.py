"""Loss functions and annealing schedules for GeoSparse-3DGS.

Implements (fully vectorized on GPU with zero `.item()` sync calls):
  1. Photometric RGB loss: (1 - lambda) * L1 + lambda * D-SSIM (pure PyTorch).
  2. Naive L1 depth loss (B1 baseline, ignoring scale/shift & inverse-depth ambiguity).
  3. Scale-invariant Global + Patch-wise Pearson correlation disparity loss (H1).
     CRITICAL: Depth-Anything-V2 outputs relative *disparity* (larger = closer),
     whereas gsplat RGB+ED outputs *expected depth* (larger = farther). We convert
     predicted depth via `pred_disp = 1 / (pred_depth + eps)` before correlation.
  4. Edge-aware depth smoothness loss (H2) with per-frame mean normalization so
     loss magnitude stays consistent across Blender, LLFF, and COLMAP scales.
  5. Combined opacity sparsity + soft binary entropy & needle-only scale anisotropy
     regularization (H3) to prune semi-transparent floaters without puffing surfels.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Pure PyTorch SSIM & Photometric Loss (zero external CUDA build needed)
# ---------------------------------------------------------------------------

def _gaussian_window(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)  # (1, 1, K, K)


def ssim_value(
    pred_hwc: torch.Tensor,
    gt_hwc: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Compute differentiable mean SSIM between two (H, W, 3) images in [0, 1]."""
    x = pred_hwc.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    y = gt_hwc.permute(2, 0, 1).unsqueeze(0)
    c = x.shape[1]
    window = _gaussian_window(window_size, sigma, x.device, x.dtype).expand(c, 1, -1, -1)
    pad = window_size // 2

    mu_x = F.conv2d(x, window, padding=pad, groups=c)
    mu_y = F.conv2d(y, window, padding=pad, groups=c)
    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(x * x, window, padding=pad, groups=c) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, window, padding=pad, groups=c) - mu_y_sq
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=c) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return (num / (den + 1e-8)).mean()


def rgb_loss(
    pred_rgb: torch.Tensor, gt_rgb: torch.Tensor, ssim_weight: float = 0.2
) -> torch.Tensor:
    """Standard 3DGS photometric objective: (1 - w) * L1 + w * (1 - SSIM)."""
    l1 = F.l1_loss(pred_rgb, gt_rgb)
    if ssim_weight <= 0.0:
        return l1
    dssim = 1.0 - ssim_value(pred_rgb, gt_rgb)
    return (1.0 - ssim_weight) * l1 + ssim_weight * dssim


# ---------------------------------------------------------------------------
# 2. Depth Prior Losses (Naive L1 vs Vectorized Scale-Invariant Pearson)
# ---------------------------------------------------------------------------

def _masked_minmax(x: torch.Tensor, m: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Branchless min-max normalization restricted to boolean mask `m`."""
    x_min = torch.where(m, x, x.detach().max()).min()
    x_max = torch.where(m, x, x.detach().min()).max()
    return (x - x_min) / (x_max - x_min + eps)


def naive_l1_depth_loss(
    pred_depth: torch.Tensor,
    mono_disp: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """B1 ablation: naive L1 between normalized depth and raw mono disparity.

    Intentionally ignores both scale/shift ambiguity and the depth-vs-disparity
    convention mismatch to verify Hypothesis H1 experimentally.
    """
    m = valid_mask > 0.5
    mf = m.to(pred_depth.dtype)
    n_valid = mf.sum()
    has_valid = (n_valid >= 64.0).to(pred_depth.dtype)

    d_pred = _masked_minmax(pred_depth, m)
    d_mono = _masked_minmax(mono_disp, m)
    l1 = (torch.abs(d_pred - d_mono) * mf).sum() / n_valid.clamp(min=1.0)
    return l1 * has_valid


def pearson_corr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale- and shift-invariant Pearson correlation coefficient in [-1, 1]."""
    xm = x - x.mean()
    ym = y - y.mean()
    num = (xm * ym).sum()
    den = torch.sqrt((xm * xm).sum().clamp(min=eps) * (ym * ym).sum().clamp(min=eps))
    return (num / (den + eps)).clamp(-1.0, 1.0)


def _masked_pearson_batched(
    px: torch.Tensor, py: torch.Tensor, pm: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked Pearson correlation for a batch of flattened patches (B, K).

    Returns:
        corr: (B,) correlation in [-1, 1]
        var_ok: (B,) boolean tensor indicating both signals have non-trivial variance
    """
    count = pm.sum(dim=1)
    safe_count = count.clamp(min=1.0)
    mx = (px * pm).sum(dim=1) / safe_count
    my = (py * pm).sum(dim=1) / safe_count
    dx = (px - mx[:, None]) * pm
    dy = (py - my[:, None]) * pm
    ss_x = (dx * dx).sum(dim=1)
    ss_y = (dy * dy).sum(dim=1)
    var_x = ss_x / safe_count
    var_y = ss_y / safe_count
    var_ok = (var_x > 1e-10) & (var_y > 1e-10)
    num = (dx * dy).sum(dim=1)
    den = torch.sqrt(ss_x * ss_y + eps)
    corr = (num / (den + eps)).clamp(-1.0, 1.0)
    return corr, var_ok


def pearson_depth_loss(
    pred_depth: torch.Tensor,
    mono_disp: torch.Tensor,
    valid_mask: torch.Tensor,
    patch_size: int = 64,
    num_patches: int = 16,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Global + Patch-wise Pearson correlation loss on aligned inverse depth.

    Fully vectorized on GPU (zero `.item()` sync calls). Converts rendered
    expected depth D_pred -> predicted disparity 1/(D_pred+eps) so it shares
    the same ordering as Depth-Anything-V2 (closer -> larger).
    """
    m = valid_mask > 0.5
    mf = m.to(pred_depth.dtype)
    n_valid = mf.sum()
    has_global = (n_valid >= 64.0).to(pred_depth.dtype)

    # Align depth direction: expected depth -> inverse depth (disparity)
    pred_disp = 1.0 / (pred_depth.clamp(min=1e-3) + eps)

    # Global masked correlation (1, H*W)
    g_corr, g_var_ok = _masked_pearson_batched(
        pred_disp.reshape(1, -1), mono_disp.reshape(1, -1), mf.reshape(1, -1)
    )
    global_loss = (1.0 - g_corr[0]) * has_global * g_var_ok[0].to(pred_depth.dtype)

    # Batched local patch correlation via single fused CUDA gather
    h, w = pred_depth.shape
    ps = min(patch_size, h, w)
    if num_patches <= 0 or ps < 16:
        return global_loss

    # Oversample candidate patches to keep enough foreground patches on Blender masks
    n_cand = num_patches * 3
    device = pred_depth.device
    y0 = torch.randint(0, h - ps + 1, (n_cand,), device=device)
    x0 = torch.randint(0, w - ps + 1, (n_cand,), device=device)
    offs = torch.arange(ps, device=device)
    ys = y0[:, None, None] + offs[None, :, None]  # (P, ps, 1)
    xs = x0[:, None, None] + offs[None, None, :]  # (P, 1, ps)

    px = pred_disp[ys, xs].reshape(n_cand, -1)
    py = mono_disp[ys, xs].reshape(n_cand, -1)
    pm = mf[ys, xs].reshape(n_cand, -1)

    p_corr, p_var_ok = _masked_pearson_batched(px, py, pm)
    p_valid = (pm.sum(dim=1) >= (0.25 * ps * ps)) & p_var_ok
    pw = p_valid.to(pred_depth.dtype)
    valid_count = pw.sum()
    local_loss = ((1.0 - p_corr) * pw).sum() / valid_count.clamp(min=1.0)
    use_local = (valid_count > 0.0).to(pred_depth.dtype)

    return 0.5 * global_loss + 0.5 * (use_local * local_loss + (1.0 - use_local) * global_loss)


# ---------------------------------------------------------------------------
# 3. Edge-Aware Depth Smoothness Loss
# ---------------------------------------------------------------------------

def edge_aware_smoothness_loss(
    pred_depth: torch.Tensor,
    gt_rgb: torch.Tensor,
    valid_mask: torch.Tensor,
    gamma: float = 10.0,
) -> torch.Tensor:
    """Mean-normalized depth smoothness weighted by exp(-gamma * |grad I|)."""
    m = valid_mask > 0.5
    mf = m.to(pred_depth.dtype)
    n_valid = mf.sum()
    has_valid = (n_valid >= 64.0).to(pred_depth.dtype)

    # Normalize depth by detached per-frame mean for cross-scene scale invariance
    mean_d = ((pred_depth * mf).sum() / n_valid.clamp(min=1.0)).detach().clamp(min=1e-4)
    d_norm = pred_depth / mean_d

    # Grayscale intensity gradient (first-order finite differences)
    gray = 0.299 * gt_rgb[..., 0] + 0.587 * gt_rgb[..., 1] + 0.114 * gt_rgb[..., 2]

    grad_dx = torch.abs(d_norm[:, 1:] - d_norm[:, :-1])
    grad_dy = torch.abs(d_norm[1:, :] - d_norm[:-1, :])
    grad_ix = torch.abs(gray[:, 1:] - gray[:, :-1])
    grad_iy = torch.abs(gray[1:, :] - gray[:-1, :])

    wx = torch.exp(-gamma * grad_ix)
    wy = torch.exp(-gamma * grad_iy)

    mx = (m[:, 1:] & m[:, :-1]).to(pred_depth.dtype)
    my = (m[1:, :] & m[:-1, :]).to(pred_depth.dtype)

    loss_x = (grad_dx * wx * mx).sum() / mx.sum().clamp(min=1.0)
    loss_y = (grad_dy * wy * my).sum() / my.sum().clamp(min=1.0)
    return 0.5 * (loss_x + loss_y) * has_valid


# ---------------------------------------------------------------------------
# 4. Floater Suppression Regularizers & Annealing Schedule
# ---------------------------------------------------------------------------

def opacity_entropy_loss(
    opacities_logit: torch.Tensor, eps: float = 1e-6, sparsity_weight: float = 0.5
) -> torch.Tensor:
    """Combined L1 opacity sparsity + soft binary entropy.

    Pure symmetric binary entropy can lock semi-transparent floaters with
    alpha > 0.5 at alpha = 1. Adding L1 sparsity tilts weak floaters toward 0
    so DefaultStrategy prunes them while keeping confident surfaces sharp.
    """
    alpha = torch.sigmoid(opacities_logit).clamp(min=eps, max=1.0 - eps)
    ent = -(alpha * torch.log(alpha) + (1.0 - alpha) * torch.log(1.0 - alpha))
    return sparsity_weight * alpha.mean() + (1.0 - sparsity_weight) * ent.mean()


def scale_anisotropy_loss(
    scales_log: torch.Tensor, max_ratio: float = 6.0, eps: float = 1e-6
) -> torch.Tensor:
    """Penalize needle-like Gaussians using `s_max / s_mid`.

    Using `s_max / s_mid` instead of `s_max / s_min` preserves flat disk-like
    surfels (s_min << s_mid ≈ s_max) that represent crisp scene surfaces.
    """
    scales = torch.exp(scales_log.clamp(min=-12.0, max=6.0))
    sorted_s, _ = torch.sort(scales, dim=-1)
    s_mid = sorted_s[..., 1]
    s_max = sorted_s[..., 2]
    ratio = s_max / (s_mid + eps)
    return F.relu(ratio - max_ratio).mean()


def get_depth_weight(
    step: int,
    max_steps: int,
    base_weight: float,
    anneal: bool = True,
    start_frac: float = 0.5,
    min_factor: float = 0.1,
) -> float:
    """Cosine annealing schedule: strong geometry prior early, fine texture late."""
    if base_weight <= 0.0:
        return 0.0
    if not anneal:
        return base_weight
    start_step = int(max_steps * start_frac)
    if step <= start_step:
        return base_weight
    progress = min(1.0, (step - start_step) / max(1, max_steps - start_step))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    factor = min_factor + (1.0 - min_factor) * cosine
    return base_weight * factor
