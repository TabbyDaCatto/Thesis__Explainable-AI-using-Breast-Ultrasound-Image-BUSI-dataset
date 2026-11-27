import glob
import os
from typing import Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


CLASS_MAP = {"benign": 0, "malignant": 1, "normal": 2}
CLASS_NAMES = ["benign", "malignant", "normal"]


def get_default_transform() -> transforms.Compose:
    """Returns standard ImageNet normalization transform for 224x224 scans."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def merge_busi_masks(raw_dataset_dir: str, output_dir: str) -> int:
    """Combines multiple lesion mask files per BUSI image into a single binary mask."""
    os.makedirs(output_dir, exist_ok=True)
    all_files = glob.glob(os.path.join(raw_dataset_dir, "**", "*.png"), recursive=True)
    base_images = [f for f in all_files if "mask" not in f]

    merged_count = 0
    for base_path in base_images:
        base_name = os.path.basename(base_path).replace(".png", "")
        folder_path = os.path.dirname(base_path)
        matching_masks = sorted(glob.glob(os.path.join(folder_path, f"{base_name}_mask*.png")))

        if not matching_masks:
            continue

        merged_mask = cv2.imread(matching_masks[0], cv2.IMREAD_GRAYSCALE)
        for mask_path in matching_masks[1:]:
            next_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            merged_mask = cv2.bitwise_or(merged_mask, next_mask)

        cv2.imwrite(os.path.join(output_dir, f"{base_name}_mask.png"), merged_mask)
        merged_count += 1

    return merged_count


class BUSIDataset(Dataset):
    """PyTorch Dataset for Breast Ultrasound Images (BUSI) with optional lesion masks."""

    def __init__(
        self,
        image_dir: str,
        mask_dir: Optional[str] = None,
        transform: Optional[transforms.Compose] = None,
    ):
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
        self.mask_dir = mask_dir
        self.transform = transform if transform is not None else get_default_transform()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple:
        img_path = self.image_paths[idx]
        filename = os.path.basename(img_path)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if "benign" in filename:
            label = CLASS_MAP["benign"]
        elif "malignant" in filename:
            label = CLASS_MAP["malignant"]
        else:
            label = CLASS_MAP["normal"]

        if self.transform:
            image = self.transform(image)

        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.mask_dir is not None:
            mask_name = filename.replace(".png", "_mask.png")
            mask_path = os.path.join(self.mask_dir, mask_name)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask_tensor = torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)
            return image, label_tensor, mask_tensor

        return image, label_tensor
