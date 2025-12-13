#!/bin/bash
# 快速训练脚本 - 充分利用双V100 GPU

conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3

echo "========================================"
echo "双GPU加速训练配置"
echo "========================================"
echo "GPU数量: 2 x Tesla V100-SXM2-32GB"
echo "Batch Size: 256 (每GPU 128)"
echo "学习率: 1.5e-3 (根据batch size线性缩放)"
echo "预计训练时间: 1-2小时 (200 epochs)"
echo "========================================"

# 基础训练 - 双GPU加速
python train.py \
    --exp-name vit_baseline_dual_gpu \
    --epochs 200 \
    --batch-size 256 \
    --lr 1.5e-3

echo "训练完成！"

