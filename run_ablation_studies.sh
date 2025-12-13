#!/bin/bash
# 消融实验批量运行脚本
# 用于验证每个组件的贡献

conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3

echo "=========================================="
echo "开始消融实验批量训练"
echo "=========================================="
echo ""

# 创建消融实验配置备份
cp configs/config_vit_cifar100.py configs/config_vit_cifar100_backup.py

# ============================================================
# 实验1: 基线（小模型，无AutoAugment）
# ============================================================
echo "[1/5] 实验1: 基线配置 (小模型, 无AutoAugment)"
echo "预期: ~60-62%"
sed -i 's/embed_dim: int = 224/embed_dim: int = 192/' configs/config_vit_cifar100.py
sed -i 's/depth: int = 10/depth: int = 9/' configs/config_vit_cifar100.py
sed -i 's/num_heads: int = 4/num_heads: int = 3/' configs/config_vit_cifar100.py
sed -i 's/use_autoaugment: bool = True/use_autoaugment: bool = False/' configs/config_vit_cifar100.py
sed -i 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' configs/config_vit_cifar100.py

python train.py --exp-name ablation_baseline --epochs 100 --lr 1.5e-3

echo "实验1完成！"
echo ""

# 恢复配置
cp configs/config_vit_cifar100_backup.py configs/config_vit_cifar100.py

# ============================================================
# 实验2: +AutoAugment
# ============================================================
echo "[2/5] 实验2: 基线 + AutoAugment"
echo "预期: ~63-65%"
sed -i 's/embed_dim: int = 224/embed_dim: int = 192/' configs/config_vit_cifar100.py
sed -i 's/depth: int = 10/depth: int = 9/' configs/config_vit_cifar100.py
sed -i 's/num_heads: int = 4/num_heads: int = 3/' configs/config_vit_cifar100.py
sed -i 's/use_autoaugment: bool = True/use_autoaugment: bool = True/' configs/config_vit_cifar100.py
sed -i 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' configs/config_vit_cifar100.py

python train.py --exp-name ablation_autoaug --epochs 100 --lr 1.5e-3

echo "实验2完成！"
echo ""

# 恢复配置
cp configs/config_vit_cifar100_backup.py configs/config_vit_cifar100.py

# ============================================================
# 实验3: +大模型
# ============================================================
echo "[3/5] 实验3: 基线 + 大模型"
echo "预期: ~63-65%"
sed -i 's/embed_dim: int = 224/embed_dim: int = 224/' configs/config_vit_cifar100.py
sed -i 's/depth: int = 10/depth: int = 10/' configs/config_vit_cifar100.py
sed -i 's/num_heads: int = 4/num_heads: int = 4/' configs/config_vit_cifar100.py
sed -i 's/use_autoaugment: bool = True/use_autoaugment: bool = False/' configs/config_vit_cifar100.py
sed -i 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' configs/config_vit_cifar100.py

python train.py --exp-name ablation_large_model --epochs 100 --lr 2e-3

echo "实验3完成！"
echo ""

# 恢复配置
cp configs/config_vit_cifar100_backup.py configs/config_vit_cifar100.py

# ============================================================
# 实验4: 无CNN Stem对比
# ============================================================
echo "[4/5] 实验4: 完整模型但无CNN Stem"
echo "预期: ~62-64%"
sed -i 's/use_cnn_stem: bool = True/use_cnn_stem: bool = False/' configs/config_vit_cifar100.py

python train.py --exp-name ablation_no_cnn_stem --epochs 100 --lr 2e-3

echo "实验4完成！"
echo ""

# 恢复配置
cp configs/config_vit_cifar100_backup.py configs/config_vit_cifar100.py

# ============================================================
# 实验5: CNN基线对比
# ============================================================
echo "[5/5] 实验5: CNN ResNet基线"
echo "预期: ~68-72%"
sed -i "s/model_type: Literal\['vit', 'cnn_baseline'\] = 'vit'/model_type: Literal['vit', 'cnn_baseline'] = 'cnn_baseline'/" configs/config_vit_cifar100.py

python train.py --exp-name ablation_cnn_baseline --epochs 100 --lr 2e-3

echo "实验5完成！"
echo ""

# 恢复原始配置
cp configs/config_vit_cifar100_backup.py configs/config_vit_cifar100.py
rm configs/config_vit_cifar100_backup.py

echo "=========================================="
echo "所有消融实验完成！"
echo "=========================================="
echo ""
echo "实验结果汇总:"
echo "1. 基线: experiments/logs/ablation_baseline_metrics.json"
echo "2. +AutoAugment: experiments/logs/ablation_autoaug_metrics.json"
echo "3. +大模型: experiments/logs/ablation_large_model_metrics.json"
echo "4. 无CNN Stem: experiments/logs/ablation_no_cnn_stem_metrics.json"
echo "5. CNN基线: experiments/logs/ablation_cnn_baseline_metrics.json"
echo ""
echo "运行结果分析脚本:"
echo "python analyze_ablation_results.py"

