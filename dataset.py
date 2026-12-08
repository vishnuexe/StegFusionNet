"""
Dataset Module

Handles image dataset loading and preprocessing for binary classification.
Supports folder structure: data/real/ and data/steg/
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Tuple, List


class SteganalysisDataset(Dataset):
    """
    Binary classification dataset for steganalysis.

    Folder structure:
        data/
        ├── real/     (label=0)
        └── steg/     (label=1)

    When cover_dir is set, __getitem__ returns (stego, cover, label) with
    synchronized augmentation.  Real images return a zero tensor for cover.
    """

    def __init__(
        self,
        data_dir: str,
        image_size: int = 256,
        grayscale: bool = False,
        transform=None,
        file_list: List[str] = None,
        explicit_labels: List[int] = None,
        cover_dir: str = None,
        explicit_cover_paths: List[str] = None,
    ):
        """
        Initialize dataset.

        Args:
            data_dir: Path to data directory with real/ and steg/ subdirs
            image_size: Target image size (resize to this)
            grayscale: If True, convert to grayscale
            transform: Additional torchvision transforms
            file_list: Optional list of specific files to use
            cover_dir: If set, load paired cover images and return triplets
            explicit_cover_paths: Parallel to file_list; None entry = no cover
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.grayscale = grayscale
        self.cover_dir = Path(cover_dir) if cover_dir else None

        # Build image list and labels
        self.image_paths = []
        self.labels = []
        self.cover_paths = []   # parallel list; None where no cover exists

        if file_list:
            # Use provided file list
            for i, fpath in enumerate(file_list):
                if os.path.exists(fpath):
                    self.image_paths.append(fpath)
                    if explicit_labels is not None:
                        self.labels.append(explicit_labels[i])
                    elif 'real' in fpath.lower():
                        self.labels.append(0)
                    else:
                        self.labels.append(1)
                    if explicit_cover_paths is not None:
                        self.cover_paths.append(explicit_cover_paths[i])
                    else:
                        self.cover_paths.append(None)
        else:
            # Scan folder structure
            self._scan_directory()

        # Set up transforms
        transform_list = []

        if grayscale:
            transform_list.append(transforms.Grayscale(num_output_channels=1))

        transform_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * (1 if grayscale else 3),
                               std=[0.5] * (1 if grayscale else 3))
        ])

        self.transform = transforms.Compose(transform_list)

        if transform:
            self.transform.transforms.extend(transform)

    def _scan_directory(self):
        """Scan data directory for real and steg images."""
        # Real images
        real_dir = self.data_dir / 'real'
        if real_dir.exists():
            for img_file in sorted(real_dir.glob('*')):
                if img_file.is_file() and img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.image_paths.append(str(img_file))
                    self.labels.append(0)  # 0 = real
                    self.cover_paths.append(None)  # no cover for real

        # Steg images
        steg_dir = self.data_dir / 'steg'
        if steg_dir.exists():
            for img_file in sorted(steg_dir.glob('*')):
                if img_file.is_file() and img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.image_paths.append(str(img_file))
                    self.labels.append(1)  # 1 = steg
                    # Derive cover path: XXXX_stego.png → cover_dir/XXXX.png
                    if self.cover_dir is not None:
                        file_id = img_file.stem.replace('_stego', '')
                        cover_p = self.cover_dir / f'{file_id}.png'
                        self.cover_paths.append(str(cover_p) if cover_p.exists() else None)
                    else:
                        self.cover_paths.append(None)

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        """
        Get single sample.

        Returns:
            If cover_dir is None: (image, label)
            If cover_dir is set:  (stego_image, cover_image, label)
                cover_image is a zero tensor for real images or missing covers.
                Augmentation (random flips) is applied identically to both.
        """
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        cover_path = self.cover_paths[idx] if self.cover_paths else None

        mode = 'RGB' if not self.grayscale else 'L'

        # Load stego/real image
        try:
            image = Image.open(img_path).convert(mode)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = Image.new(mode, (self.image_size, self.image_size))

        if self.cover_dir is None:
            # Standard path — no cover needed
            image = self.transform(image)
            return image, label

        # Joint path — load cover and apply synchronized transforms
        if cover_path is not None and os.path.exists(cover_path):
            try:
                cover = Image.open(cover_path).convert(mode)
            except Exception:
                cover = Image.new(mode, (self.image_size, self.image_size))
        else:
            cover = Image.new(mode, (self.image_size, self.image_size))

        # Shared random flip (before ToTensor/Normalize) for stego+cover
        import random
        hflip = random.random() < 0.5
        vflip = random.random() < 0.5

        def apply_transforms(img):
            if self.grayscale:
                img = transforms.Grayscale(num_output_channels=1)(img)
            img = transforms.Resize((self.image_size, self.image_size))(img)
            if hflip:
                img = transforms.functional.hflip(img)
            if vflip:
                img = transforms.functional.vflip(img)
            img = transforms.ToTensor()(img)
            img = transforms.Normalize(
                mean=[0.5] * (1 if self.grayscale else 3),
                std=[0.5] * (1 if self.grayscale else 3)
            )(img)
            return img

        image = apply_transforms(image)
        cover = apply_transforms(cover)

        return image, cover, label

    def get_splits(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
        train_percentage: float = 100
    ) -> Tuple['SteganalysisDataset', 'SteganalysisDataset', 'SteganalysisDataset']:
        """
        Split dataset into train, val, test subsets with optional percentage sampling.

        Args:
            train_ratio: Fraction for training
            val_ratio: Fraction for validation
            seed: Random seed
            train_percentage: Percentage of dataset to use (1-100). Default 100 uses full dataset.

        Returns:
            train_dataset, val_dataset, test_dataset
        """
        rng = np.random.default_rng(seed)
        n = len(self)
        labels_array = np.array(self.labels)
        indices = np.arange(n)

        # Stratified sampling if train_percentage < 100 (maintain class balance)
        if train_percentage < 100:
            sampled_indices = []
            for label in np.unique(labels_array):
                class_indices = np.where(labels_array == label)[0]
                sample_size = max(1, int(len(class_indices) * train_percentage / 100))
                sampled_class_indices = rng.choice(class_indices, size=sample_size, replace=False)
                sampled_indices.extend(sampled_class_indices)
            indices = np.array(sampled_indices)

        # Class-stratified train/val/test split: each split gets the same per-class
        # ratios, so the test set is class-balanced (CLAUDE.md hard constraint).
        labels_sel = labels_array[indices]
        train_idx, val_idx, test_idx = [], [], []
        for label in np.unique(labels_sel):
            cls = indices[labels_sel == label].copy()
            rng.shuffle(cls)
            m = len(cls)
            tr = int(train_ratio * m)
            va = int(val_ratio * m)
            train_idx.extend(cls[:tr])
            val_idx.extend(cls[tr:tr + va])
            test_idx.extend(cls[tr + va:])
        train_idx = np.array(train_idx); rng.shuffle(train_idx)
        val_idx = np.array(val_idx);     rng.shuffle(val_idx)
        test_idx = np.array(test_idx);   rng.shuffle(test_idx)

        # Create subset datasets
        train_dataset = self._create_subset(train_idx, f"{self.data_dir}_train")
        val_dataset = self._create_subset(val_idx, f"{self.data_dir}_val")
        test_dataset = self._create_subset(test_idx, f"{self.data_dir}_test")

        return train_dataset, val_dataset, test_dataset

    def _create_subset(self, indices: np.ndarray, name: str) -> 'SteganalysisDataset':
        """Create a subset of the dataset."""
        cover_list = [self.cover_paths[i] for i in indices] if self.cover_paths else None
        subset = SteganalysisDataset(
            data_dir=str(self.data_dir),
            image_size=self.image_size,
            grayscale=self.grayscale,
            file_list=[self.image_paths[i] for i in indices],
            explicit_labels=[self.labels[i] for i in indices],
            cover_dir=str(self.cover_dir) if self.cover_dir else None,
            explicit_cover_paths=cover_list,
        )
        return subset


def create_dataloaders(
    config: dict,
    train_ratio: float = None,
    val_ratio: float = None,
    cover_dir: str = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, val, test dataloaders.

    Args:
        config: Configuration dictionary
        train_ratio: Override config train ratio
        val_ratio: Override config val ratio
        cover_dir: If set, dataset returns (stego, cover, label) triplets

    Returns:
        train_loader, val_loader, test_loader
    """
    if train_ratio is None:
        train_ratio = config['data_split']['train_ratio']
    if val_ratio is None:
        val_ratio = config['data_split']['val_ratio']

    # Create dataset
    dataset = SteganalysisDataset(
        data_dir=config['dataset']['path'],
        image_size=config['dataset']['image_size'],
        grayscale=config['dataset']['grayscale'],
        cover_dir=cover_dir,
    )

    # Get train_percentage from config (default to 100 if not present)
    train_percentage = config['dataset'].get('train_percentage', 100)

    # Print original dataset size
    total_size = len(dataset)
    print(f"\n{'='*50}")
    print(f"Original dataset size: {total_size}")

    # Split with percentage sampling
    train_dataset, val_dataset, test_dataset = dataset.get_splits(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=config['seed'],
        train_percentage=train_percentage
    )

    # Add augmentation to training split only (flips are steg-safe)
    # Skip when cover_dir is set: augmentation is handled inside __getitem__
    # to keep stego and cover in sync.
    if cover_dir is None:
        for t in [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]:
            train_dataset.transform.transforms.insert(0, t)

    # Calculate and print actual sizes
    used_size = len(train_dataset) + len(val_dataset) + len(test_dataset)
    print(f"Using {used_size} samples ({100 * used_size / total_size:.1f}%)")
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Total batches per epoch: {len(train_dataset) // config['training']['batch_size'] + (1 if len(train_dataset) % config['training']['batch_size'] != 0 else 0)}")
    print(f"{'='*50}\n")

    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['device']['num_workers'],
        pin_memory=config['device']['pin_memory']
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['device']['num_workers'],
        pin_memory=config['device']['pin_memory']
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['device']['num_workers'],
        pin_memory=config['device']['pin_memory']
    )

    return train_loader, val_loader, test_loader
