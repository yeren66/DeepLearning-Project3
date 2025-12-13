"""
Configuration file for Vision Transformer CIFAR-100 training.
All hyperparameters and settings are centralized here for easy experimentation.
"""

import os
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Config:
    # ============================================================
    # Experiment & Paths
    # ============================================================
    exp_name: str = "vit_cifar100_baseline"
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
    # Model Architecture
    # ============================================================
    model_type: Literal['vit', 'cnn_baseline'] = 'vit'
    
    # Vision Transformer settings
    img_size: int = 32  # CIFAR-100 image size
    patch_size: int = 4  # Patch size (4, 8, or 16)
    in_channels: int = 3
    num_classes: int = 100
    
    # 🚀 改进: 增加模型容量以提升表达能力
    embed_dim: int = 224  # Embedding dimension (192 → 224)
    depth: int = 10  # Number of transformer blocks (9 → 10)
    num_heads: int = 4  # Number of attention heads (3 → 4)
    mlp_ratio: float = 4.0  # MLP hidden dim = embed_dim * mlp_ratio
    
    qkv_bias: bool = True
    # 🚀 改进: 增加Dropout正则化防止过拟合
    drop_rate: float = 0.1  # Dropout rate (0.0 → 0.1)
    attn_drop_rate: float = 0.1  # Attention dropout rate (0.0 → 0.1)
    drop_path_rate: float = 0.2  # Stochastic depth rate (0.1 → 0.2)
    
    # Innovation options
    use_cnn_stem: bool = True  # Use CNN stem instead of pure patch embedding
    pos_encoding_type: Literal['learnable', 'sinusoidal'] = 'learnable'
    pool_type: Literal['cls', 'mean'] = 'cls'  # Pooling method for classification
    
    # ============================================================
    # Training Settings
    # ============================================================
    seed: int = 42
    num_epochs: int = 200
    batch_size: int = 256  # 双GPU优化 (128 → 256)
    num_workers: int = 8  # 增加数据加载线程 (4 → 8)
    pin_memory: bool = True
    
    # Optimizer
    optimizer: str = 'adamw'
    # 🚀 改进: 优化学习率以配合更大batch size和模型
    learning_rate: float = 2e-3  # (1e-3 → 2e-3)
    weight_decay: float = 0.05
    betas: tuple = (0.9, 0.95)  # (0.9, 0.999) → (0.9, 0.95)
    grad_clip: float = 1.0  # Gradient clipping
    
    # 🚀 改进: Label Smoothing提升泛化能力
    label_smoothing: float = 0.1  # 新增: 软化标签
    
    # Learning rate scheduler
    lr_scheduler: str = 'cosine'
    warmup_epochs: int = 15  # (10 → 15) 增加warmup稳定训练
    min_lr: float = 1e-6
    
    # ============================================================
    # Data Augmentation
    # ============================================================
    # Basic augmentation
    random_crop_padding: int = 4
    random_horizontal_flip: bool = True
    
    # Advanced augmentation
    # 🚀 改进: 启用AutoAugment显著提升泛化能力
    use_autoaugment: bool = True  # (False → True) ⭐ 重要改进
    use_randaugment: bool = False
    use_cutout: bool = True
    cutout_length: int = 16
    
    # Mixup & CutMix
    use_mixup: bool = True
    use_cutmix: bool = True
    mixup_alpha: float = 0.8
    cutmix_alpha: float = 1.0
    mixup_prob: float = 0.5  # Probability of applying mixup/cutmix
    
    # Normalization (CIFAR-100 statistics)
    mean: tuple = (0.5071, 0.4867, 0.4408)
    std: tuple = (0.2675, 0.2565, 0.2761)
    
    # ============================================================
    # Logging & Checkpointing
    # ============================================================
    print_freq: int = 50  # Print frequency (batches)
    eval_freq: int = 1  # Evaluation frequency (epochs)
    save_freq: int = 10  # Checkpoint save frequency (epochs)
    save_best: bool = True
    
    # ============================================================
    # Device
    # ============================================================
    device: str = 'cuda'  # 'cuda' or 'cpu'
    
    def __post_init__(self):
        """Create necessary directories."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)


# Default config instance
config = Config()


# ============================================================
# Ablation Study Configs
# ============================================================

def get_patch_size_ablation_config(patch_size: int):
    """Config for patch size ablation study."""
    cfg = Config()
    cfg.patch_size = patch_size
    cfg.exp_name = f"vit_patch{patch_size}"
    return cfg


def get_cnn_stem_ablation_config(use_cnn_stem: bool):
    """Config for CNN stem ablation study."""
    cfg = Config()
    cfg.use_cnn_stem = use_cnn_stem
    cfg.exp_name = f"vit_cnn_stem_{use_cnn_stem}"
    return cfg


def get_augmentation_ablation_config(use_mixup: bool, use_cutmix: bool):
    """Config for augmentation ablation study."""
    cfg = Config()
    cfg.use_mixup = use_mixup
    cfg.use_cutmix = use_cutmix
    cfg.exp_name = f"vit_mixup_{use_mixup}_cutmix_{use_cutmix}"
    return cfg


def get_cnn_baseline_config():
    """Config for CNN baseline."""
    cfg = Config()
    cfg.model_type = 'cnn_baseline'
    cfg.exp_name = "cnn_baseline"
    return cfg
