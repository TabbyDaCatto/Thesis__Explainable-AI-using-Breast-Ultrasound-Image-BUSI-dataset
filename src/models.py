import torch
import torch.nn as nn
from torchvision.models import (
    resnet50, ResNet50_Weights,
    convnext_tiny, ConvNeXt_Tiny_Weights,
    vit_b_16, ViT_B_16_Weights,
    swin_t, Swin_T_Weights,
)


def decouple_resnet_relus(model: nn.Module) -> nn.Module:
    """Replaces shared/in-place ReLUs in ResNet Bottlenecks for DeepLIFT compatibility."""
    for module in model.modules():
        if hasattr(module, "relu") and isinstance(module.relu, nn.ReLU):
            module.relu = nn.ReLU(inplace=False)
        if module.__class__.__name__ == "Bottleneck":
            module.relu1 = nn.ReLU(inplace=False)
            module.relu2 = nn.ReLU(inplace=False)
            module.relu3 = nn.ReLU(inplace=False)

            def make_forward(m):
                def forward(x):
                    identity = x
                    out = m.relu1(m.bn1(m.conv1(x)))
                    out = m.relu2(m.bn2(m.conv2(out)))
                    out = m.bn3(m.conv3(out))
                    if m.downsample is not None:
                        identity = m.downsample(x)
                    out += identity
                    return m.relu3(out)
                return forward

            module.forward = make_forward(module)
    return model


def build_model(model_name: str, num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Instantiates a supported vision backbone adapted for clinical classification."""
    name = model_name.lower()

    if name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model = decouple_resnet_relus(model)
    elif name == "convnext":
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    elif name == "vit":
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    elif name == "swin":
        weights = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        model = swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {model_name}")

    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = False

    return model


def load_trained_model(
    model_name: str, weight_path: str, device: torch.device, num_classes: int = 3
) -> nn.Module:
    """Loads saved checkpoint weights into an XAI-ready architecture."""
    model = build_model(model_name, num_classes=num_classes, pretrained=False)
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device).eval()
