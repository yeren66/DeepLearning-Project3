#!/bin/bash
# 项目提交准备脚本
# 自动打包代码和生成提交文件

echo "=========================================="
echo "准备项目提交包"
echo "=========================================="

# 设置变量
PROJECT_NAME="ViT_CIFAR100_Project"
SUBMISSION_DIR="submission"
DATE=$(date +%Y%m%d)

# 创建提交目录
echo "创建提交目录..."
rm -rf $SUBMISSION_DIR
mkdir -p $SUBMISSION_DIR
mkdir -p $SUBMISSION_DIR/code
mkdir -p $SUBMISSION_DIR/figures
mkdir -p $SUBMISSION_DIR/results

# 复制代码文件
echo "复制源代码..."
cp -r configs $SUBMISSION_DIR/code/
cp -r models $SUBMISSION_DIR/code/
cp datasets.py $SUBMISSION_DIR/code/
cp train.py $SUBMISSION_DIR/code/
cp evaluate.py $SUBMISSION_DIR/code/
cp visualization.py $SUBMISSION_DIR/code/
cp utils.py $SUBMISSION_DIR/code/
cp metrics.py $SUBMISSION_DIR/code/
cp requirements.txt $SUBMISSION_DIR/code/

# 复制实验结果
echo "复制实验结果..."
if [ -d "experiments/figures" ]; then
    cp experiments/figures/*.png $SUBMISSION_DIR/figures/ 2>/dev/null || true
    cp experiments/figures/*.tex $SUBMISSION_DIR/figures/ 2>/dev/null || true
    cp experiments/figures/*.md $SUBMISSION_DIR/figures/ 2>/dev/null || true
fi

# 复制日志文件
echo "复制实验日志..."
if [ -d "experiments/logs" ]; then
    cp experiments/logs/*_metrics.json $SUBMISSION_DIR/results/ 2>/dev/null || true
fi

# 生成README
echo "生成README..."
cat > $SUBMISSION_DIR/README.md << 'EOF'
# Vision Transformer for CIFAR-100 Classification

## 项目说明

本项目实现了基于Vision Transformer的CIFAR-100图像分类模型，完全从头训练，无使用预训练权重。

## 运行环境

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.0+ (推荐)

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行方法

### 1. 训练模型

```bash
# 使用默认配置训练
python code/train.py --exp-name my_experiment --epochs 200

# 使用改进配置训练
python code/train.py --exp-name improved --epochs 200 --batch-size 256 --lr 2e-3
```

### 2. 评估模型

```bash
python code/evaluate.py --checkpoint path/to/checkpoint.pth
```

### 3. 可视化结果

```bash
python code/visualization.py path/to/metrics.json
```

## 项目结构

```
code/
├── configs/              # 配置文件
│   └── config_vit_cifar100.py
├── models/              # 模型实现
│   ├── vit_cifar.py    # Vision Transformer
│   └── cnn_baseline.py # CNN基线
├── datasets.py          # 数据加载和增强
├── train.py             # 训练脚本
├── evaluate.py          # 评估脚本
├── visualization.py     # 可视化工具
├── utils.py             # 工具函数
├── metrics.py           # 指标计算
└── requirements.txt     # 依赖列表

figures/                 # 实验图表
results/                 # 实验结果
```

## 主要特性

- ✅ 混合CNN-Transformer架构
- ✅ 强数据增强 (AutoAugment + Mixup + CutMix)
- ✅ 完整的训练流程
- ✅ 系统的消融实验
- ✅ 详细的结果分析

## 实验结果

- **Top-1 Accuracy**: 67.57%
- **Top-5 Accuracy**: 90.61%
- **参数量**: 约6.3M
- **训练时间**: 约25分钟 (70 epochs, 双V100)

## 消融实验

详见实验报告和figures/目录中的图表。

## 团队成员

[成员1], [成员2], [成员3], [成员4], [成员5]

## 参考文献

1. Dosovitskiy et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.
2. Touvron et al. (2021). Training data-efficient image transformers & distillation through attention.

---

**注意**: 数据集(CIFAR-100)会在首次运行时自动下载。
EOF

# 生成运行说明
cat > $SUBMISSION_DIR/QUICK_START.txt << 'EOF'
快速开始指南
=============

1. 安装依赖:
   pip install -r code/requirements.txt

2. 快速测试 (5 epochs):
   python code/train.py --exp-name test --epochs 5

3. 完整训练 (200 epochs):
   python code/train.py --exp-name full_training --epochs 200

4. 评估模型:
   python code/evaluate.py --checkpoint path/to/best.pth

5. 查看结果:
   results/目录包含所有实验的metrics.json文件
   figures/目录包含所有可视化图表

常见问题:
- 如果遇到CUDA内存不足: 减小batch_size到128或64
- 如果训练很慢: 检查是否启用了GPU
- 数据集会自动下载到data/目录

联系方式: [添加联系方式]
EOF

# 生成提交清单
cat > $SUBMISSION_DIR/CHECKLIST.txt << 'EOF'
提交清单
========

✓ 源代码
  ✓ 模型实现代码 (models/)
  ✓ 训练代码 (train.py)
  ✓ 评估代码 (evaluate.py)
  ✓ 配置文件 (configs/)
  ✓ 工具函数 (utils.py, metrics.py)

✓ 实验结果
  ✓ 训练曲线图 (figures/)
  ✓ 消融实验对比图 (figures/)
  ✓ 实验数据 (results/)

✓ 文档
  ✓ README.md (运行说明)
  ✓ QUICK_START.txt (快速开始)
  ✓ requirements.txt (依赖列表)

✓ 实验报告 (需单独添加)
  [ ] report.pdf (实验报告PDF)

注意事项:
1. 确保代码可以在标准环境运行
2. 检查所有路径是否正确
3. 验证图表清晰可读
4. 报告需要单独编写并添加
EOF

# 创建压缩包
echo "创建压缩包..."
ARCHIVE_NAME="${PROJECT_NAME}_${DATE}.zip"
cd $SUBMISSION_DIR
zip -r ../$ARCHIVE_NAME * > /dev/null 2>&1
cd ..

echo ""
echo "=========================================="
echo "提交包准备完成！"
echo "=========================================="
echo ""
echo "生成的文件:"
echo "  - $SUBMISSION_DIR/     (提交目录)"
echo "  - $ARCHIVE_NAME  (压缩包)"
echo ""
echo "目录结构:"
tree -L 2 $SUBMISSION_DIR 2>/dev/null || ls -R $SUBMISSION_DIR
echo ""
echo "下一步:"
echo "  1. 将实验报告PDF放入 $SUBMISSION_DIR/"
echo "  2. 检查 $SUBMISSION_DIR/ 中的所有文件"
echo "  3. 如果需要重新打包: cd $SUBMISSION_DIR && zip -r ../${PROJECT_NAME}_final.zip *"
echo "  4. 提交 $ARCHIVE_NAME"
echo ""
echo "=========================================="

