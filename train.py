"""
Training Script for Steganalysis Detection

Main training loop using patch-based features and attention mechanism.
"""
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path

from utils import load_config, save_config, set_seed, get_device, ensure_directories, log_message
from dataset import create_dataloaders
from patch_extractor import PatchExtractor
from feature_extractor import HandcraftedFeatureExtractor
from attention_model import PatchAttentionModel


def create_ffn_classifier(input_dim: int, hidden_dims: list, output_dim: int,
                         dropout: float = 0.2, leaky_relu: float = 0.2) -> nn.Module:
    """Create FFN classifier."""
    layers = [
        nn.Linear(input_dim, hidden_dims[0]),
        nn.LeakyReLU(leaky_relu),
        nn.Dropout(0.5),
        nn.Linear(hidden_dims[0], hidden_dims[1]),
        nn.LeakyReLU(leaky_relu),
        nn.Dropout(dropout),
        nn.Linear(hidden_dims[1], output_dim),
    ]
    return nn.Sequential(*layers)


class SteganalysisDetector(nn.Module):
    """Complete steganalysis detection model."""

    def __init__(self, config: dict):
        """
        Initialize detector model.

        Args:
            config: Configuration dictionary
        """
        super().__init__()
        self.config = config

        # Patch parameters
        self.num_patches = config['patch']['max_patches']

        # Feature extractor is not a module (uses functions)
        self.feature_extractor = HandcraftedFeatureExtractor(config)
        feature_dim = self.feature_extractor.num_features

        # Learned feature mixer config (optional)
        mixer_cfg    = config['attention'].get('feature_mixer', {})
        mixer_enabled = mixer_cfg.get('enabled', False)
        mixer_version = mixer_cfg.get('version', '1.0')
        num_mixed    = 0
        num_mixed_2d = 0
        if mixer_enabled:
            if mixer_version in ('2.0', '3.0'):
                num_mixed_2d = mixer_cfg.get('num_mixed', 16)
            else:  # '1.0' or unspecified
                num_mixed    = mixer_cfg.get('num_mixed', 16)

        num_raw_maps  = self.feature_extractor.num_feature_maps
        pool_size     = self.feature_extractor._pool_size()
        # mixer_pool_size: resolution at which maps are fed to the mixer.
        # Version 2.0 uses pool_size (4×4). Version 3.0 uses a higher resolution.
        mixer_pool_size = mixer_cfg.get('mixer_pool_size', pool_size)

        # Raw patch pixels (no feature extraction)
        use_raw_patches = config['features'].get('use_raw_patches', False)
        if use_raw_patches:
            ps            = self.feature_extractor._pool_size() or 4
            in_chans      = 1 if config['dataset']['grayscale'] else 3
            raw_patch_dim = in_chans * ps * ps
        else:
            raw_patch_dim = 0

        # Attention model
        self.attention = PatchAttentionModel(
            num_patches=self.num_patches,
            feature_dim=feature_dim,
            embedding_dim=config['attention']['embedding_dim'],
            num_heads=config['attention']['num_heads'],
            num_layers=config['attention']['num_layers'],
            dropout=config['attention']['dropout'],
            num_mixed_features=num_mixed,
            num_mixed_features_2d=num_mixed_2d,
            num_raw_maps=num_raw_maps,
            pool_size=pool_size,
            raw_patch_dim=raw_patch_dim,
            mixer_version=mixer_version,
            mixer_pool_size=mixer_pool_size,
        )

        # FFN classifier
        ffn_input_dim = self.attention.output_dim
        self.classifier = create_ffn_classifier(
            input_dim=ffn_input_dim,
            hidden_dims=config['ffn']['hidden_dims'],
            output_dim=config['ffn']['output_dim'],
            dropout=config['ffn']['dropout'],
            leaky_relu=config['ffn']['leaky_relu_negative_slope']
        )

    def forward(self, patch_features: torch.Tensor) -> tuple:
        """
        Forward pass.

        Args:
            patch_features: Tensor of shape (batch_size, num_patches, feature_dim)

        Returns:
            logits: Tensor of shape (batch_size, 2)
            attention_weights: Tensor of shape (batch_size, num_patches, num_patches)
        """
        # Apply attention
        attended, attention_weights = self.attention(patch_features)

        # Classification
        logits = self.classifier(attended)

        return logits, attention_weights


def init_wandb(config):
    """
    Initialize wandb run if enabled in config.

    Returns wandb run object, or None if disabled / not requested.

    Raises ImportError if wandb is enabled but not installed.
    """
    wb_cfg = config.get('wandb', {})

    if not wb_cfg.get('enable', False) or wb_cfg.get('mode', 'online') == 'disabled':
        print("W&B logging disabled")
        return None

    try:
        import wandb
    except ImportError:
        raise ImportError(
            "wandb is enabled in config but not installed. "
            "Install it with: pip install wandb"
        )

    run = wandb.init(
        project=wb_cfg.get('project', 'steg-detection'),
        entity=wb_cfg.get('entity') or None,
        name=wb_cfg.get('run_name') or None,
        mode=wb_cfg.get('mode', 'online'),
        config=config,
    )

    print(f"W&B logging enabled")
    print(f"Project: {wb_cfg.get('project', 'steg-detection')}")
    print(f"Run name: {run.name}")

    return run


def precompute_features(loader, model, config, device):
    """
    Run patch extraction + feature extraction once over the entire loader.

    Patches are moved to `device` so feature extraction runs on GPU.

    For mixed_features1.0 / vanilla:
        Returns TensorDataset of (features, labels)
        features shape: (total, N, num_features)

    For mixed_features2.0:
        Returns TensorDataset of (features_combined, labels)
        features_combined shape: (total, N, num_features + K*ps^2)
        The last K*ps^2 elements per patch are the flattened pooled feature maps
        needed by the 2D conv mixer.
    """
    mixer_cfg        = config['attention'].get('feature_mixer', {})
    mixer_version    = mixer_cfg.get('version', '1.0')
    use_2d_mixer     = mixer_cfg.get('enabled', False) and mixer_version in ('2.0', '3.0')
    mixer_pool_size  = mixer_cfg.get('mixer_pool_size',
                                     model.feature_extractor._pool_size() or 4)
    use_raw_patches  = config['features'].get('use_raw_patches', False)

    patch_extractor = PatchExtractor(
        patch_size=config['patch']['size'],
        stride=config['patch']['stride'],
        max_patches=config['patch']['max_patches'],
        random_sampling=config['patch']['random_sampling']
    )
    all_features = []
    all_labels = []
    for images, labels in loader:
        # batch_patches: (B, N_patches, C, H, W)
        batch_patches, _ = patch_extractor.extract_patches_batch(images)
        B, N, C, H, W = batch_patches.shape
        # Move all patches to GPU and process in one batched call
        patches_flat = batch_patches.view(B * N, C, H, W).to(device)
        feats_flat = model.feature_extractor.extract_features_batch(patches_flat)
        # feats_flat: (B*N, num_features)

        if use_2d_mixer:
            # For version 3.0: extract maps at mixer_pool_size (e.g. 8×8) so the
            # Conv2d mixer sees more spatial detail before pooling to 4×4.
            # For version 2.0: extract at default pool_size (4×4) as before.
            mps = mixer_pool_size if mixer_version == '3.0' else None
            maps_flat = model.feature_extractor.extract_feature_maps_pooled_batch(
                patches_flat, override_ps=mps)
            maps_flat = maps_flat.reshape(B * N, -1)
            feats_flat = torch.cat([feats_flat, maps_flat], dim=1)

        if use_raw_patches:
            # Spatially pool raw patches to P×P (same grid as other features)
            # to avoid the C×H×W=1024 memory blow-up during precomputation.
            # This is pure spatial downsampling — no filter, no transform.
            ps = model.feature_extractor._pool_size() or 4
            raw_pooled = torch.nn.functional.adaptive_avg_pool2d(
                patches_flat.float(), (ps, ps)
            )                                                          # (B*N, C, ps, ps)
            raw_flat = raw_pooled.reshape(B * N, -1)                  # (B*N, C*ps*ps)
            feats_flat = torch.cat([feats_flat, raw_flat], dim=1)

        # → (B, N, total_dim); store on CPU
        all_features.append(feats_flat.view(B, N, -1).cpu())
        all_labels.extend(labels.tolist())

    features_tensor = torch.cat(all_features, dim=0)
    labels_tensor   = torch.tensor(all_labels)
    return TensorDataset(features_tensor, labels_tensor)


def train_epoch(model: nn.Module, train_loader, optimizer, loss_fn, device, config):
    """Train for one epoch. Expects loader to yield (patch_features, labels)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (patch_features, labels) in enumerate(train_loader):
        patch_features = patch_features.to(device)
        labels = labels.to(device)

        # Forward pass
        logits, _ = model(patch_features)

        # Loss
        loss = loss_fn(logits, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if config['training']['grad_clip_norm']:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['grad_clip_norm'])

        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 10 == 0:
            log_message(f"Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}",
                       config['logging']['verbose'])

    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    return avg_loss, accuracy


def validate(model: nn.Module, val_loader, loss_fn, device, config):
    """Validate model. Expects loader to yield (patch_features, labels)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for patch_features, labels in val_loader:
            patch_features = patch_features.to(device)
            labels = labels.to(device)

            # Forward
            logits, _ = model(patch_features)

            # Loss
            loss = loss_fn(logits, labels)

            # Metrics
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total

    return avg_loss, accuracy


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Training steganalysis detector')
    parser.add_argument('--config', default='config.yaml', help='Path to config file')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    log_message(f"Loaded config from {args.config}", verbose=True)

    # Initialize wandb (must come before any logging)
    run = init_wandb(config)
    if run is not None:
        import wandb

    # Set seed
    set_seed(config['seed'])

    # Get device
    device = get_device(config)
    log_message(f"Using device: {device}", verbose=True)

    # Ensure directories
    ensure_directories(config)

    # Save config to logs
    save_config(config, os.path.join(config['logging']['log_dir'], 'config.yaml'))

    # Create dataloaders
    log_message("Creating dataloaders...", verbose=True)
    train_loader, val_loader, test_loader = create_dataloaders(config)
    log_message(f"Train: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}",
               verbose=True)

    # Create model
    log_message("Creating model...", verbose=True)
    model = SteganalysisDetector(config).to(device)

    # Precompute patch features for all splits (moves CPU work out of the epoch loop)
    log_message("Precomputing patch features for all splits...", verbose=True)
    train_feat_ds = precompute_features(train_loader, model, config, device)
    val_feat_ds   = precompute_features(val_loader,   model, config, device)
    test_feat_ds  = precompute_features(test_loader,  model, config, device)
    train_loader = DataLoader(train_feat_ds, batch_size=config['training']['batch_size'],
                              shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_feat_ds,   batch_size=config['training']['batch_size'],
                              num_workers=0)
    test_loader  = DataLoader(test_feat_ds,  batch_size=config['training']['batch_size'],
                              num_workers=0)
    log_message("Feature precomputation complete.", verbose=True)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log_message(f"Total parameters: {total_params:,}", verbose=True)

    # --- Architecture verification logging ---
    configured_heads = config['attention']['num_heads']
    actual_heads = model.attention.layers[0].num_heads
    configured_layers = config['attention']['num_layers']
    actual_layers = len(model.attention.layers)
    print(f"[ARCH] Configured attention heads  : {configured_heads}")
    print(f"[ARCH] Actual attention heads      : {actual_heads}")
    print(f"[ARCH] Configured transformer layers: {configured_layers}")
    print(f"[ARCH] Actual transformer layers   : {actual_layers}")
    print(f"[ARCH] Total trainable parameters  : {total_params:,}")
    print(f"[ARCH] Model summary:\n{model}")
    assert actual_heads == configured_heads, \
        f"Head count mismatch! Config says {configured_heads} but model has {actual_heads} heads."
    assert actual_layers == configured_layers, \
        f"Model layer mismatch! Config says {configured_layers} but model has {actual_layers} layers."

    # Optimizer
    weight_decay = float(config['training']['weight_decay'])
    if config['training']['optimizer'] == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=config['training']['learning_rate'],
                               weight_decay=weight_decay)
    elif config['training']['optimizer'] == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'],
                             weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=config['training']['learning_rate'],
                            weight_decay=weight_decay)

    # Scheduler
    if config['training']['scheduler'] == 'ReduceLROnPlateau':
        scheduler_params = config['training']['scheduler_params']

        scheduler_params['factor'] = float(scheduler_params['factor'])
        scheduler_params['patience'] = int(scheduler_params['patience'])
        scheduler_params['min_lr'] = float(scheduler_params['min_lr'])

        scheduler = ReduceLROnPlateau(optimizer, mode='min',
                                     **scheduler_params)
    else:
        scheduler = None

    # Loss function
    if config['ffn']['output_dim'] == 2:
        loss_fn = nn.CrossEntropyLoss()
    else:
        raise ValueError(
            f"output_dim={config['ffn']['output_dim']} is not supported. "
            "Only output_dim=2 (CrossEntropyLoss) is implemented."
        )

    # Training loop
    log_message("Starting training...", verbose=True)
    best_val_acc = 0.0
    best_model_path = os.path.join(config['logging']['model_save_dir'], 'best_model.pth')

    for epoch in range(1, config['training']['epochs'] + 1):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, loss_fn, device, config)

        # Validate
        val_loss, val_acc = validate(model, val_loader, loss_fn, device, config)

        # Formatted epoch summary
        print(f"\nEpoch [{epoch}/{config['training']['epochs']}]")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_acc * 100:.2f}%")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_acc * 100:.2f}%")
        print('-' * 35)

        # Log to wandb
        if run is not None:
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_accuracy': train_acc,
                'val_loss': val_loss,
                'val_accuracy': val_acc,
                'learning_rate': optimizer.param_groups[0]['lr'],
            }, step=epoch)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'val_acc': val_acc,
            }, best_model_path)
            log_message(f"Best model saved with val_acc: {val_acc:.4f}", verbose=True)

        # Scheduler step
        if scheduler:
            scheduler.step(val_loss)

        # Save checkpoint
        if epoch % config['logging']['save_frequency'] == 0:
            ckpt_path = os.path.join(config['logging']['model_save_dir'], f'ckpt_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'val_acc': val_acc,
            }, ckpt_path)

    log_message("Training completed!", verbose=True)
    log_message(f"Best validation accuracy: {best_val_acc:.4f}", verbose=True)

    # Log best model artifact to wandb
    if run is not None and config.get('wandb', {}).get('log_model', True):
        artifact = wandb.Artifact(
            name='best_model',
            type='model',
            metadata={
                'val_accuracy': float(best_val_acc),
                'epochs': config['training']['epochs'],
                'architecture': 'SteganalysisDetector',
            },
        )
        artifact.add_file(best_model_path)
        run.log_artifact(artifact)
        log_message("Best model artifact uploaded to W&B", verbose=True)

    # Test
    log_message("Testing on test set...", verbose=True)
    best_ckpt = torch.load(best_model_path)
    model.load_state_dict(best_ckpt['model_state_dict'])
    test_loss, test_acc = validate(model, test_loader, loss_fn, device, config)
    log_message(f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.4f}", verbose=True)

    # Log test metrics and attention map images to wandb
    if run is not None:
        wandb.log({'test_loss': test_loss, 'test_accuracy': test_acc})

        if config['interpretability']['save_attention_maps']:
            attn_dir = Path(config['interpretability']['attention_maps_dir'])
            overlays_dir = attn_dir / 'overlays'
            search_dir = overlays_dir if overlays_dir.exists() else attn_dir
            png_files = sorted(search_dir.glob('*.png'))[:5]
            if png_files:
                wandb.log({
                    'attention_maps': [
                        wandb.Image(str(f), caption=f.stem) for f in png_files
                    ]
                })
                log_message(f"Logged {len(png_files)} attention map image(s) to W&B", verbose=True)

    # Clean shutdown
    if run is not None:
        wandb.finish()
        log_message("W&B run finished", verbose=True)


if __name__ == '__main__':
    main()
