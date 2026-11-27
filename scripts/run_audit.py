import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.audits import (
    benchmark_pipeline_latency,
    compute_pointing_game_and_energy,
    inject_synthetic_shadow,
)
from src.data import BUSIDataset
from src.models import load_trained_model
from src.xai import compute_deeplift, compute_gradcam, compute_ig


def get_xai_fn(method: str):
    method = method.lower()
    if method == "gradcam":
        return lambda m, name, img, dev, tc=None: compute_gradcam(m, name, img, dev, target_class=tc)
    if method == "ig":
        return lambda m, name, img, dev, tc=None: compute_ig(m, img, dev, target_class=tc)
    if method == "deeplift":
        return lambda m, name, img, dev, tc=None: compute_deeplift(m, img, dev, target_class=tc)
    raise ValueError(f"Unsupported XAI method: {method}")


def main():
    parser = argparse.ArgumentParser(description="Clinical XAI Localization & Counterfactual Auditor")
    parser.add_argument("--model", type=str, default="convnext", choices=["resnet50", "convnext", "vit", "swin"])
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pth model weights")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to test images directory")
    parser.add_argument("--mask_dir", type=str, required=True, help="Path to ground-truth masks directory")
    parser.add_argument("--xai", type=str, default="deeplift", choices=["gradcam", "ig", "deeplift"])
    parser.add_argument("--shadow_test", action="store_true", help="Run RQ2 counterfactual shadow perturbation audit")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running {args.model.upper()} + {args.xai.upper()} audit on {device}...")

    model = load_trained_model(args.model, args.weights, device)
    dataset = BUSIDataset(args.image_dir, mask_dir=args.mask_dir)
    xai_fn = get_xai_fn(args.xai)

    # 1. RQ1: Localization Fidelity
    hits, energies = [], []
    for idx in range(len(dataset)):
        img, lbl, msk = dataset[idx]
        if lbl.item() == 2 or msk.sum() == 0:
            continue
        heatmap, probs = xai_fn(model, args.model, img, device)
        if probs.argmax() == lbl.item():
            hit, energy = compute_pointing_game_and_energy(heatmap, msk.squeeze().numpy())
            hits.append(hit)
            energies.append(energy)

    print(f"\n--- RQ1 Localization Fidelity ({len(hits)} tumors audited) ---")
    print(f"Pointing Game Accuracy : {np.mean(hits) * 100:.2f}%")
    print(f"Lesion Energy Ratio    : {np.mean(energies):.2f}%")

    # 2. RQ2: Optional Counterfactual Shadow Perturbation
    if args.shadow_test:
        tested, flipped = 0, 0
        for idx in range(len(dataset)):
            img, lbl, _ = dataset[idx]
            if lbl.item() != 2:
                continue
            with torch.no_grad():
                orig_pred = model(img.unsqueeze(0).to(device)).argmax(dim=1).item()
            if orig_pred != 2:
                continue
            tested += 1
            fake_tensor, _, _ = inject_synthetic_shadow(img)
            with torch.no_grad():
                fake_pred = model(fake_tensor.unsqueeze(0).to(device)).argmax(dim=1).item()
            if fake_pred != 2:
                flipped += 1
        print(f"\n--- RQ2 Counterfactual Shadow Audit ({tested} normal scans) ---")
        print(f"Diagnostic Flip Rate   : {(flipped / max(tested, 1)) * 100:.2f}%")

    # 3. RQ3: Latency Benchmark
    sample_imgs = [dataset[i][0] for i in range(min(25, len(dataset)))]
    timing = benchmark_pipeline_latency(model, args.model, xai_fn, sample_imgs, device)
    print(f"\n--- RQ3 Single-Frame Latency ---")
    print(f"Inference: {timing['inference_ms']} ms | XAI: {timing['xai_ms']} ms | Total: {timing['total_ms']} ms/scan")


if __name__ == "__main__":
    main()
