"""
Utility functions for steganalysis detection
"""
import os
import random
import numpy as np
import torch
import yaml
from pathlib import Path


def load_config(config_path='config.yaml'):
    """
    Load configuration from YAML file.
    Resolves dataset.path from datasets[dataset.active] if present.

    Args:
        config_path: Path to config.yaml

    Returns:
        dict: Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Auto-resolve dataset.path from active selector
    if 'datasets' in config and 'active' in config.get('dataset', {}):
        active = config['dataset']['active']
        if active in config['datasets']:
            config['dataset']['path'] = config['datasets'][active]

    return config


def save_config(config, save_path):
    """Save configuration to YAML file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(config):
    """Get torch device based on configuration."""
    if config['device']['gpu'] and torch.cuda.is_available():
        device = torch.device(f"cuda:{config['device']['gpu_id']}")
    else:
        device = torch.device("cpu")
    return device


def ensure_directories(config):
    """Create necessary directories from config."""
    os.makedirs(config['logging']['log_dir'], exist_ok=True)
    os.makedirs(config['logging']['model_save_dir'], exist_ok=True)
    if config['interpretability']['save_attention_maps']:
        os.makedirs(config['interpretability']['attention_maps_dir'], exist_ok=True)


def log_message(msg, verbose=True):
    """Print log message with timestamp."""
    if verbose:
        print(f"[INFO] {msg}")


def count_parameters(model):
    """Count total trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
