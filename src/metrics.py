"""Evaluation metrics (PSNR, SSIM, LPIPS) and rendering FPS benchmark."""

from __future__ import annotations

import time
from typing import Callable, Dict

import lpips
import torch

from .losses import ssim_value


def compute_psnr(pred_hwc: torch.Tensor, gt_hwc: torch.Tensor) -> float:
    """Compute PSNR (dB) between two (H, W, 3) images clamped to [0, 1]."""
    mse = torch.mean((pred_hwc.clamp(0.0, 1.0) - gt_hwc.clamp(0.0, 1.0)) ** 2).item()
    if mse < 1e-10:
        return 100.0
    return float(-10.0 * torch.log10(torch.tensor(mse)).item())


class Evaluator:
    """Reusable GPU evaluator computing PSNR (up), SSIM (up), and LPIPS-Alex (down)."""

    def __init__(self, device: torch.device, lpips_net: str = "alex") -> None:
        self.device = device
        self.lpips_fn = lpips.LPIPS(net=lpips_net, verbose=False).to(device).eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def compute_metrics(self, pred_hwc: torch.Tensor, gt_hwc: torch.Tensor) -> Dict[str, float]:
        pred = pred_hwc.clamp(0.0, 1.0)
        gt = gt_hwc.clamp(0.0, 1.0)
        psnr = compute_psnr(pred, gt)
        ssim = float(ssim_value(pred, gt).item())

        # LPIPS expects (1, 3, H, W) in [-1, 1]
        p_in = pred.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        g_in = gt.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        lp = float(self.lpips_fn(p_in, g_in).item())
        return {"psnr": psnr, "ssim": ssim, "lpips": lp}


@torch.no_grad()
def benchmark_fps(
    render_fn: Callable[[int], object],
    num_views: int,
    warmup_iters: int = 10,
    measure_iters: int = 50,
) -> float:
    """Measure synchronized steady-state rendering frame rate (FPS)."""
    if num_views <= 0:
        return 0.0
    for i in range(warmup_iters):
        render_fn(i % num_views)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(measure_iters):
        render_fn(i % num_views)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return float(measure_iters / elapsed)
