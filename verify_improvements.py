#!/usr/bin/env python3
"""
验证所有改进配置是否正确应用
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs.config_vit_cifar100 import config

def verify_config():
    """验证配置改进"""
    print("=" * 60)
    print("验证改进配置")
    print("=" * 60)
    
    issues = []
    improvements = []
    
    # 检查1: AutoAugment
    if config.use_autoaugment:
        improvements.append("✅ AutoAugment: 已启用")
    else:
        issues.append("❌ AutoAugment: 未启用（应该为True）")
    
    # 检查2: 模型容量
    if config.embed_dim == 224:
        improvements.append(f"✅ 嵌入维度: {config.embed_dim} (正确)")
    else:
        issues.append(f"❌ 嵌入维度: {config.embed_dim} (应该为224)")
    
    if config.depth == 10:
        improvements.append(f"✅ 模型深度: {config.depth} (正确)")
    else:
        issues.append(f"❌ 模型深度: {config.depth} (应该为10)")
    
    if config.num_heads == 4:
        improvements.append(f"✅ 注意力头数: {config.num_heads} (正确)")
    else:
        issues.append(f"❌ 注意力头数: {config.num_heads} (应该为4)")
    
    # 检查3: Dropout
    if config.drop_rate == 0.1:
        improvements.append(f"✅ Dropout: {config.drop_rate} (正确)")
    else:
        issues.append(f"❌ Dropout: {config.drop_rate} (应该为0.1)")
    
    if config.attn_drop_rate == 0.1:
        improvements.append(f"✅ Attention Dropout: {config.attn_drop_rate} (正确)")
    else:
        issues.append(f"❌ Attention Dropout: {config.attn_drop_rate} (应该为0.1)")
    
    if config.drop_path_rate == 0.2:
        improvements.append(f"✅ Drop Path: {config.drop_path_rate} (正确)")
    else:
        issues.append(f"❌ Drop Path: {config.drop_path_rate} (应该为0.2)")
    
    # 检查4: 学习率
    if config.learning_rate == 2e-3:
        improvements.append(f"✅ 学习率: {config.learning_rate} (正确)")
    elif config.learning_rate == 0.002:
        improvements.append(f"✅ 学习率: {config.learning_rate} (正确)")
    else:
        issues.append(f"❌ 学习率: {config.learning_rate} (应该为2e-3)")
    
    if config.warmup_epochs == 15:
        improvements.append(f"✅ Warmup轮数: {config.warmup_epochs} (正确)")
    else:
        issues.append(f"❌ Warmup轮数: {config.warmup_epochs} (应该为15)")
    
    if config.betas == (0.9, 0.95):
        improvements.append(f"✅ Betas: {config.betas} (正确)")
    else:
        issues.append(f"❌ Betas: {config.betas} (应该为(0.9, 0.95))")
    
    # 检查5: Label Smoothing
    if hasattr(config, 'label_smoothing'):
        if config.label_smoothing == 0.1:
            improvements.append(f"✅ Label Smoothing: {config.label_smoothing} (正确)")
        else:
            issues.append(f"❌ Label Smoothing: {config.label_smoothing} (应该为0.1)")
    else:
        issues.append("❌ Label Smoothing: 未配置（应该添加 label_smoothing=0.1）")
    
    # 检查6: Batch Size
    if config.batch_size == 256:
        improvements.append(f"✅ Batch Size: {config.batch_size} (双GPU优化)")
    else:
        issues.append(f"⚠️  Batch Size: {config.batch_size} (推荐256)")
    
    if config.num_workers == 8:
        improvements.append(f"✅ Num Workers: {config.num_workers} (正确)")
    else:
        issues.append(f"⚠️  Num Workers: {config.num_workers} (推荐8)")
    
    # 打印结果
    print("\n🎯 已应用的改进:")
    for imp in improvements:
        print(f"  {imp}")
    
    if issues:
        print("\n⚠️  发现的问题:")
        for issue in issues:
            print(f"  {issue}")
        print("\n建议: 检查并修正上述配置")
        return False
    else:
        print("\n✅ 所有改进配置正确！")
        return True


def verify_environment():
    """验证运行环境"""
    print("\n" + "=" * 60)
    print("验证运行环境")
    print("=" * 60)
    
    import torch
    
    # PyTorch版本
    print(f"\n✅ PyTorch版本: {torch.__version__}")
    
    # CUDA
    if torch.cuda.is_available():
        print(f"✅ CUDA可用: 是")
        print(f"✅ CUDA版本: {torch.version.cuda}")
        print(f"✅ GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   - GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("❌ CUDA不可用")
    
    # 依赖包
    try:
        import torchvision
        print(f"✅ torchvision: {torchvision.__version__}")
    except:
        print("❌ torchvision未安装")
    
    try:
        import numpy
        print(f"✅ numpy: {numpy.__version__}")
    except:
        print("❌ numpy未安装")
    
    try:
        import matplotlib
        print(f"✅ matplotlib: {matplotlib.__version__}")
    except:
        print("❌ matplotlib未安装")
    
    return torch.cuda.is_available()


def calculate_model_size():
    """估算模型大小"""
    print("\n" + "=" * 60)
    print("模型规格估算")
    print("=" * 60)
    
    # 估算参数量
    embed_dim = config.embed_dim
    depth = config.depth
    num_heads = config.num_heads
    mlp_ratio = config.mlp_ratio
    patch_size = config.patch_size
    img_size = config.img_size
    
    num_patches = (img_size // patch_size) ** 2
    
    # Patch embedding (简化估算)
    if config.use_cnn_stem:
        patch_params = (3*48*3*3 + 48*96*3*3 + 96*embed_dim*3*3)
    else:
        patch_params = 3 * patch_size * patch_size * embed_dim
    
    # Transformer blocks
    # Attention: QKV + output projection
    attn_params = embed_dim * embed_dim * 3 + embed_dim * embed_dim
    # MLP
    mlp_hidden = int(embed_dim * mlp_ratio)
    mlp_params = embed_dim * mlp_hidden + mlp_hidden * embed_dim
    # Layer Norm
    ln_params = embed_dim * 2
    
    block_params = attn_params + mlp_params + ln_params * 2
    
    # Classification head
    head_params = embed_dim * config.num_classes
    
    # Total
    total_params = patch_params + (num_patches + 1) * embed_dim + depth * block_params + head_params
    
    print(f"\n配置:")
    print(f"  - 嵌入维度: {embed_dim}")
    print(f"  - 深度: {depth}")
    print(f"  - 注意力头数: {num_heads}")
    print(f"  - Patch大小: {patch_size}×{patch_size}")
    print(f"  - Patch数量: {num_patches}")
    print(f"  - CNN Stem: {'启用' if config.use_cnn_stem else '禁用'}")
    
    print(f"\n估算参数量:")
    print(f"  - Patch Embedding: ~{patch_params/1e6:.2f}M")
    print(f"  - Transformer Blocks: ~{depth * block_params/1e6:.2f}M")
    print(f"  - 位置编码: ~{(num_patches + 1) * embed_dim/1e6:.2f}M")
    print(f"  - 分类头: ~{head_params/1e6:.2f}M")
    print(f"  - 总计: ~{total_params/1e6:.2f}M")
    
    print(f"\n对比:")
    print(f"  - 基线配置: ~4.2M")
    print(f"  - 当前配置: ~{total_params/1e6:.1f}M")
    print(f"  - 增长: +{(total_params/4.2e6 - 1)*100:.0f}%")


def main():
    """主函数"""
    print("\n🔍 Vision Transformer 改进配置验证工具\n")
    
    # 验证配置
    config_ok = verify_config()
    
    # 验证环境
    env_ok = verify_environment()
    
    # 模型规格
    calculate_model_size()
    
    # 总结
    print("\n" + "=" * 60)
    print("验证总结")
    print("=" * 60)
    
    if config_ok and env_ok:
        print("\n✅ 所有检查通过！可以开始训练。")
        print("\n🚀 开始训练命令:")
        print("   conda activate PyTorch-2.3.1")
        print("   cd /root/sy/DeepLearning-Project3")
        print("   python train.py --exp-name vit_improved_v1 --epochs 200")
        print("\n📊 预期结果: 64% → 70-72% (Top-1 Accuracy)")
        return 0
    else:
        print("\n⚠️  发现问题，请先修正配置或环境。")
        return 1


if __name__ == "__main__":
    exit(main())

