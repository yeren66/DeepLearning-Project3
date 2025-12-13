"""
Improved Configuration for Vision Transformer CIFAR-100 training.
Target: 70%+ Top-1 Accuracy
"""

import os
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class ImprovedConfig:
    """
    Improved Configuration - Target: 70%+ Accuracy
    
    Key Improvements:
    1. Enable AutoAugment
    2. Increase model capacity (depth=10, dim=224)
    3. Label Smoothing
    4. Optimize learning rate and warmup
    """
    
    # ============================================================
    # Experiment & Paths
    # ============================================================
    exp_name: str = "vit_improved_70plus"
    project_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
    ))
    checkpoint_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "checkpoints"
    ))
    log_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "logs"
    ))
    
    # ============================================================
    # Model Architecture - IMPROVED
    # ============================================================
    model_type: Literal['vit', 'cnn_baseline'] = 'vit'
    
    img_size: int = 32
    patch_size: int = 4  # Keep 4 - optimal for CIFAR
    in_channels: int = 3
    num_classes: int = 100
    
    # Improvement 1: Increase model capacity
    embed_dim: int = 224        # 192 → 224
    depth: int = 10             # 9 → 10
    num_heads: int = 4          # 3 → 4
    mlp_ratio: float = 4.0
    
    qkv_bias: bool = True
    
    # Improvement 2: Stronger dropout regularization
    drop_rate: float = 0.1      # 0.0 → 0.1
    attn_drop_rate: float = 0.1 # 0.0 → 0.1
    drop_path_rate: float = 0.2 # 0.1 → 0.2
    
    # Architecture options
    use_cnn_stem: bool = True   # Keep CNN stem - crucial!
    pos_encoding_type: Literal['learnable', 'sinusoidal'] = 'learnable'
    pool_type: Literal['cls', 'mean'] = 'cls'
    
    # ============================================================
    # Training Settings - IMPROVED
    # ============================================================
    seed: int = 42
    num_epochs: int = 200
    batch_size: int = 256       # Dual GPU
    num_workers: int = 8        # 4 → 8
    pin_memory: bool = True
    
    # Optimizer
    optimizer: str = 'adamw'
    
    # Improvement 3: Optimize learning rate
    learning_rate: float = 2e-3  # 1.5e-3 → 2e-3 (more aggressive)
    weight_decay: float = 0.05
    betas: tuple = (0.9, 0.95)   # (0.9, 0.999) → (0.9, 0.95)
    grad_clip: float = 1.0
    
    # Improvement 4: Label Smoothing
    label_smoothing: float = 0.1  # Soften labels, improve generalization
    
    # Learning rate scheduler
    lr_scheduler: str = 'cosine'
    warmup_epochs: int = 15      # 10 → 15
    min_lr: float = 1e-6
    
    # ============================================================
    # Data Augmentation - IMPROVED
    # ============================================================
    # Basic augmentation
    random_crop_padding: int = 4
    random_horizontal_flip: bool = True
    
    # Improvement 5: Enable AutoAugment
    use_autoaugment: bool = True   # False → True
    use_randaugment: bool = False  # Choose one
    use_cutout: bool = True
    cutout_length: int = 16
    
    # Mixup & CutMix - Keep strong augmentation
    use_mixup: bool = True
    use_cutmix: bool = True
    mixup_alpha: float = 0.8
    cutmix_alpha: float = 1.0
    mixup_prob: float = 0.5
    
    # Normalization (CIFAR-100 statistics)
    mean: tuple = (0.5071, 0.4867, 0.4408)
    std: tuple = (0.2675, 0.2565, 0.2761)
    
    # ============================================================
    # Logging & Checkpointing
    # ============================================================
    print_freq: int = 50
    eval_freq: int = 1
    save_freq: int = 10
    save_best: bool = True
    
    # ============================================================
    # Device
    # ============================================================
    device: str = 'cuda'
    
    def __post_init__(self):
        """Create necessary directories."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)


# Improved config instance
improved_config = ImprovedConfig()


# ============================================================
# Quick Training Script
# ============================================================
"""
Usage:

# Method 1: Import improved config in train.py
from configs.config_vit_improved import improved_config as config

# Method 2: Override parameters via command line
python train.py --exp-name vit_improved --epochs 200 --batch-size 256 --lr 2e-3

# Expected Results:
- Current baseline: ~64%
- Improved config: ~68-72%
- Improvement: +4-8%

# Key Improvements:
1. AutoAugment: +2-4%
2. Model capacity: +2-4%
3. Dropout enhancement: +0.5-1%
4. LR optimization: +1-2%
"""

