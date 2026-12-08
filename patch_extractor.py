"""
Patch Extraction Module

Extracts fixed grid patches from images with configurable:
- patch size
- stride
- random sampling
- overlapping/non-overlapping modes
"""
import numpy as np
import torch
from typing import Tuple, List


class PatchExtractor:
    """
    Extract patches from images using fixed grid.

    Replaces facial region extraction with configurable patch sampling.
    """

    def __init__(
        self,
        patch_size: int = 32,
        stride: int = 32,
        max_patches: int = 64,
        random_sampling: bool = False,
        padding: str = 'valid'
    ):
        """
        Initialize patch extractor.

        Args:
            patch_size: Size of square patches (patch_size × patch_size)
            stride: Stride for grid extraction
            max_patches: Maximum number of patches to extract
            random_sampling: If True, randomly sample max_patches from available
            padding: 'valid' (no padding) or 'same' (zero padding to maintain size)
        """
        self.patch_size = patch_size
        self.stride = stride
        self.max_patches = max_patches
        self.random_sampling = random_sampling
        self.padding = padding

    def extract_patches(self, image: torch.Tensor) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Extract patches from a single image.

        Args:
            image: Tensor of shape (C, H, W) or (H, W) for grayscale

        Returns:
            patches: Tensor of shape (num_patches, C, patch_size, patch_size)
            patch_coords: List of (top, left) coordinates for each patch
        """
        if image.dim() == 2:
            # Grayscale: add channel dimension
            image = image.unsqueeze(0)

        C, H, W = image.shape
        patches = []
        coords = []

        # Generate grid positions
        for top in range(0, H - self.patch_size + 1, self.stride):
            for left in range(0, W - self.patch_size + 1, self.stride):
                patch = image[
                    :,
                    top: top + self.patch_size,
                    left: left + self.patch_size
                ]
                patches.append(patch)
                coords.append((top, left))

        if len(patches) == 0:
            # If no patches fit with given stride, extract one centered patch
            top = max(0, (H - self.patch_size) // 2)
            left = max(0, (W - self.patch_size) // 2)
            patch = image[
                :,
                top: top + self.patch_size,
                left: left + self.patch_size
            ]
            patches.append(patch)
            coords.append((top, left))

        # Random sampling if enabled
        if self.random_sampling and len(patches) > self.max_patches:
            indices = np.random.choice(len(patches), self.max_patches, replace=False)
            patches = [patches[i] for i in indices]
            coords = [coords[i] for i in indices]

        # Take first max_patches
        patches = patches[:self.max_patches]
        coords = coords[:self.max_patches]

        # Pad with zeros if fewer patches than max_patches
        if len(patches) < self.max_patches:
            num_padding = self.max_patches - len(patches)
            zero_patch = torch.zeros_like(patches[0])
            patches.extend([zero_patch] * num_padding)
            coords.extend([(0, 0)] * num_padding)

        patches_tensor = torch.stack(patches)  # (num_patches, C, patch_size, patch_size)

        return patches_tensor, coords

    def extract_patches_batch(self, images: torch.Tensor) -> Tuple[torch.Tensor, List]:
        """
        Extract patches from a batch of images.

        Args:
            images: Tensor of shape (B, C, H, W) or (B, H, W) for grayscale

        Returns:
            batch_patches: Tensor of shape (B, num_patches, C, patch_size, patch_size)
            batch_coords: List of coordinate lists
        """
        batch_patches = []
        batch_coords = []

        for i in range(images.shape[0]):
            image = images[i]
            patches, coords = self.extract_patches(image)
            batch_patches.append(patches)
            batch_coords.append(coords)

        batch_patches = torch.stack(batch_patches)  # (B, num_patches, C, patch_size, patch_size)

        return batch_patches, batch_coords

    def get_num_patches(self, image_height: int, image_width: int) -> int:
        """Calculate total number of patches for given image size."""
        num_vertical = (image_height - self.patch_size) // self.stride + 1
        num_horizontal = (image_width - self.patch_size) // self.stride + 1

        total = num_vertical * num_horizontal

        if total == 0:
            return 1  # At least one patch

        return min(total, self.max_patches)
