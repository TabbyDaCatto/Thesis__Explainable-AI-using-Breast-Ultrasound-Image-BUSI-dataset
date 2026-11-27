import time
from typing import Callable, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.xai import denormalize


def compute_pointing_game_and_energy(
    heatmap: np.ndarray, gt_mask: np.ndarray
) -> Tuple[float, float]:
    """Computes Pointing Game hit (1.0 or 0.0) and Lesion Heatmap Energy Ratio (%)."""
    max_y, max_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    hit = float(gt_mask[max_y, max_x] == 1.0)
    energy_ratio = (np.sum(heatmap * gt_mask) / (np.sum(heatmap) + 1e-8)) * 100.0
    return hit, float(energy_ratio)


def inject_synthetic_shadow(
    img_tensor: torch.Tensor,
    center_x: int = 112,
    center_y: int = 125,
    radius: int = 42,
    attenuation: float = 0.88,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Injects a 2D Gaussian hypoechoic shadow onto a normalized scan for counterfactual testing."""
    h, w = img_tensor.shape[1], img_tensor.shape[2]
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_sq = (x_grid - center_x) ** 2 + (y_grid - center_y) ** 2

    gaussian_shadow = np.exp(-dist_sq / (2 * (radius ** 2))).astype(np.float32)
    fake_gt_mask = (dist_sq <= radius ** 2).astype(np.float32)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    norm_rgb = denormalize(img_tensor).astype(np.float32)
    fake_rgb = norm_rgb * (1.0 - attenuation * gaussian_shadow[:, :, None])
    fake_tensor = torch.from_numpy(((fake_rgb - mean) / std).transpose(2, 0, 1)).float()

    return fake_tensor, fake_rgb, fake_gt_mask


def benchmark_pipeline_latency(
    model: nn.Module,
    model_name: str,
    xai_fn: Callable,
    sample_imgs: list,
    device: torch.device,
    warmup_runs: int = 3,
) -> Dict[str, float]:
    """Profiles forward inference and XAI attribution runtime (ms/scan) with CUDA sync."""
    model.eval()

    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = model(sample_imgs[0].unsqueeze(0).to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    inf_times = []
    for img in sample_imgs:
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(img.unsqueeze(0).to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        inf_times.append((time.perf_counter() - t0) * 1000.0)

    _ = xai_fn(model, model_name, sample_imgs[0], device)
    if device.type == "cuda":
        torch.cuda.synchronize()

    xai_times = []
    for img in sample_imgs:
        t0 = time.perf_counter()
        _ = xai_fn(model, model_name, img, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        xai_times.append((time.perf_counter() - t0) * 1000.0)

    avg_inf = float(np.mean(inf_times))
    avg_xai = float(np.mean(xai_times))
    return {
        "inference_ms": round(avg_inf, 2),
        "xai_ms": round(avg_xai, 2),
        "total_ms": round(avg_inf + avg_xai, 2),
    }
