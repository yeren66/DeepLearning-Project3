"""
Vision Transformer (ViT) implementation for CIFAR-100.
Supports various configurations and innovations for ablation studies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class PatchEmbedding(nn.Module):
    """
    Image to Patch Embedding using linear projection.
    Converts image into non-overlapping patches and projects them to embedding dimension.
    """
    
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # Linear projection of flattened patches
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            (B, num_patches, embed_dim)
        """
        B, C, H, W = x.shape
        x = self.proj(x)  # (B, embed_dim, H//P, W//P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class CNNStem(nn.Module):
    """
    CNN stem as an alternative to patch embedding.
    Uses convolutional layers to extract features before feeding to transformer.
    """
    
    def __init__(
        self,
        img_size: int = 32,
        in_channels: int = 3,
        embed_dim: int = 192,
        patch_size: int = 4
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # CNN stem: gradually reduce spatial size and increase channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim // 4, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim // 4),
            nn.GELU(),
            
            nn.Conv2d(embed_dim // 4, embed_dim // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        
        # Calculate output size after stem
        self.num_patches = (img_size // 4) ** 2  # Assuming stride 2 twice
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            (B, num_patches, embed_dim)
        """
        x = self.stem(x)  # (B, embed_dim, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer.
    Supports both learnable and sinusoidal encodings.
    """
    
    def __init__(
        self,
        num_patches: int,
        embed_dim: int,
        encoding_type: str = 'learnable'
    ):
        super().__init__()
        self.encoding_type = encoding_type
        
        if encoding_type == 'learnable':
            # Learnable positional embedding
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        elif encoding_type == 'sinusoidal':
            # Fixed sinusoidal positional encoding
            pos_embed = self._get_sinusoidal_encoding(num_patches + 1, embed_dim)
            self.register_buffer('pos_embed', pos_embed)
        else:
            raise ValueError(f"Unknown encoding type: {encoding_type}")
    
    def _get_sinusoidal_encoding(self, num_positions: int, embed_dim: int):
        """Generate sinusoidal positional encodings."""
        position = torch.arange(num_positions).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        
        pos_embed = torch.zeros(1, num_positions, embed_dim)
        pos_embed[0, :, 0::2] = torch.sin(position * div_term)
        pos_embed[0, :, 1::2] = torch.cos(position * div_term)
        return pos_embed
    
    def forward(self, x):
        """Add positional encoding to input."""
        return x + self.pos_embed


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample.
    Used for regularization in vision transformers.
    """
    
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class MLP(nn.Module):
    """
    MLP block for transformer.
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention module.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x):
        """
        Args:
            x: (B, N, C) where N is number of tokens
        Returns:
            (B, N, C)
        """
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each: (B, num_heads, N, head_dim)
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, num_heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # (B, N, C)
        
        # Output projection
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class TransformerBlock(nn.Module):
    """
    Transformer encoder block.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            drop=drop
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, N, C)
        Returns:
            (B, N, C)
        """
        # Self-attention with residual connection
        x = x + self.drop_path(self.attn(self.norm1(x)))
        
        # MLP with residual connection
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer for CIFAR-100 classification.
    
    Supports various configurations:
    - CNN stem vs. pure patch embedding
    - Learnable vs. sinusoidal positional encoding
    - CLS token vs. global average pooling
    - Stochastic depth regularization
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_classes = config.num_classes
        self.embed_dim = config.embed_dim
        
        # Patch embedding or CNN stem
        if config.use_cnn_stem:
            self.patch_embed = CNNStem(
                img_size=config.img_size,
                in_channels=config.in_channels,
                embed_dim=config.embed_dim,
                patch_size=config.patch_size
            )
        else:
            self.patch_embed = PatchEmbedding(
                img_size=config.img_size,
                patch_size=config.patch_size,
                in_channels=config.in_channels,
                embed_dim=config.embed_dim
            )
        
        num_patches = self.patch_embed.num_patches
        
        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(
            num_patches=num_patches,
            embed_dim=config.embed_dim,
            encoding_type=config.pos_encoding_type
        )
        
        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, config.depth)]
        
        # Transformer encoder blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=config.embed_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                qkv_bias=config.qkv_bias,
                drop=config.drop_rate,
                attn_drop=config.attn_drop_rate,
                drop_path=dpr[i]
            )
            for i in range(config.depth)
        ])
        
        self.norm = nn.LayerNorm(config.embed_dim)
        
        # Classification head
        self.head = nn.Linear(config.embed_dim, config.num_classes)
        
        # Pooling type
        self.pool_type = config.pool_type
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
    
    def forward_features(self, x):
        """
        Extract features from input images.
        
        Args:
            x: (B, C, H, W)
        Returns:
            (B, embed_dim)
        """
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, num_patches + 1, embed_dim)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        
        # Pooling
        if self.pool_type == 'cls':
            # Use CLS token
            x = x[:, 0]
        elif self.pool_type == 'mean':
            # Global average pooling
            x = x[:, 1:].mean(dim=1)
        else:
            raise ValueError(f"Unknown pool type: {self.pool_type}")
        
        return x
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: (B, C, H, W)
        Returns:
            (B, num_classes)
        """
        x = self.forward_features(x)
        x = self.head(x)
        return x


def create_model(config):
    """
    Factory function to create model based on config.
    
    Args:
        config: Configuration object
    
    Returns:
        Model instance
    """
    if config.model_type == 'vit':
        model = VisionTransformer(config)
    elif config.model_type == 'cnn_baseline':
        from .cnn_baseline import CNNBaseline
        model = CNNBaseline(config)
    else:
        raise ValueError(f"Unknown model type: {config.model_type}")
    
    return model
