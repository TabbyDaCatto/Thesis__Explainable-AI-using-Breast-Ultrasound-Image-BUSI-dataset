from typing import Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from captum.attr import DeepLift, IntegratedGradients


def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """Reverts ImageNet normalization back to HWC RGB numpy array."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
    return np.clip(std * img + mean, 0, 1)


def get_target_layer(model: nn.Module, model_name: str) -> Tuple[nn.Module, str]:
    name = model_name.lower()
    if "resnet" in name:
        return model.layer4[-1], "cnn"
    if "convnext" in name:
        return model.features[-1][-1], "cnn"
    if "vit" in name:
        return model.encoder.layers[-1].ln_1, "vit"
    if "swin" in name:
        return model.features[-1][-1].norm1, "swin"
    raise ValueError(f"Unknown model_name: {model_name}")


def _reshape_activations(tensor: torch.Tensor, arch_type: str) -> torch.Tensor:
    """Standardizes CNN and Vision Transformer tensors into (B, C, H, W) format."""
    if arch_type == "cnn":
        return tensor
    if arch_type == "vit":
        tokens = tensor[:, 1:, :]
        b, n, c = tokens.shape
        h = w = int(n ** 0.5)
        return tokens.reshape(b, h, w, c).permute(0, 3, 1, 2)
    if arch_type == "swin":
        return tensor.permute(0, 3, 1, 2)
    raise ValueError(f"Unsupported arch_type: {arch_type}")


def compute_gradcam(
    model: nn.Module,
    model_name: str,
    img_tensor: torch.Tensor,
    device: torch.device,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    target_layer, arch_type = get_target_layer(model, model_name)
    activations, gradients = [], []

    handle_f = target_layer.register_forward_hook(
        lambda m, i, o: activations.append(_reshape_activations(o, arch_type))
    )
    handle_b = target_layer.register_full_backward_hook(
        lambda m, gi, go: gradients.append(_reshape_activations(go[0], arch_type))
    )

    try:
        inp = img_tensor.unsqueeze(0).to(device).requires_grad_(True)
        out = model(inp)
        probs = F.softmax(out, dim=1).detach().cpu().numpy()[0]
        target_class = int(probs.argmax()) if target_class is None else int(target_class)

        model.zero_grad()
        out[0, target_class].backward()

        grads = gradients[0].detach().cpu().numpy()[0]
        fmaps = activations[0].detach().cpu().numpy()[0]

        weights = np.mean(grads, axis=(1, 2))
        cam = np.maximum(np.sum(weights[:, None, None] * fmaps, axis=0), 0)
        cam = cv2.resize(cam, (224, 224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, probs
    finally:
        handle_f.remove()
        handle_b.remove()


def compute_ig(
    model: nn.Module,
    img_tensor: torch.Tensor,
    device: torch.device,
    target_class: Optional[int] = None,
    n_steps: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    inp = img_tensor.unsqueeze(0).to(device).requires_grad_(True)
    with torch.no_grad():
        probs = F.softmax(model(inp), dim=1).cpu().numpy()[0]

    target_class = int(probs.argmax()) if target_class is None else int(target_class)
    ig = IntegratedGradients(model)
    attributions = ig.attribute(inp, baselines=torch.zeros_like(inp), target=target_class, n_steps=n_steps)

    attr_np = attributions.squeeze(0).detach().cpu().numpy()
    heatmap = np.mean(np.abs(attr_np), axis=0)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap, probs


def compute_deeplift(
    model: nn.Module,
    img_tensor: torch.Tensor,
    device: torch.device,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    inp = img_tensor.unsqueeze(0).to(device).requires_grad_(True)
    with torch.no_grad():
        probs = F.softmax(model(inp), dim=1).cpu().numpy()[0]

    target_class = int(probs.argmax()) if target_class is None else int(target_class)
    dl = DeepLift(model)
    attributions = dl.attribute(inp, baselines=torch.zeros_like(inp), target=target_class)

    attr_np = attributions.squeeze(0).detach().cpu().numpy()
    heatmap = np.mean(np.abs(attr_np), axis=0)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap, probs
