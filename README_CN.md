# Vision Transformer 用于 CIFAR-100 图像分类

一个完整的 Vision Transformer (ViT) 实现，用于 CIFAR-100 图像分类，从头训练，支持各种架构创新和消融实验。

## 📋 项目概述

本项目实现了一个基于 Vision Transformer 的模型，用于 CIFAR-100 分类**完全从头训练**（无预训练权重）。实现包括：

- **灵活的 ViT 架构**，具有可配置的组件
- **多种创新选项**用于消融研究
- **强大的数据增强**（Mixup、CutMix、AutoAugment）
- **完整的训练流程**，包含预热和余弦学习率调度
- **评估和可视化工具**
- **CNN 基线**用于对比

### 主要特性

✅ **无预训练权重** - 所有模型在 CIFAR-100 上从头训练  
✅ **模块化设计** - 易于修改和实验  
✅ **配置驱动** - 所有超参数集中配置  
✅ **支持消融研究** - 通过配置标志切换架构  
✅ **可复现** - 固定随机种子和文档化配置  

---

## 🏗️ 项目结构

```
project3/
├── configs/
│   └── config_vit_cifar100.py       # 配置和超参数
├── models/
│   ├── __init__.py
│   ├── vit_cifar.py                 # Vision Transformer 实现
│   └── cnn_baseline.py              # CNN 基线用于对比
├── data/                             # CIFAR-100 数据集（自动下载）
├── experiments/
│   ├── checkpoints/                 # 保存的模型检查点
│   └── logs/                        # 训练日志和指标
├── datasets.py                       # 数据集加载和增强
├── train.py                          # 训练脚本
├── evaluate.py                       # 评估脚本
├── utils.py                          # 工具函数
├── metrics.py                        # 指标计算
├── visualization.py                  # 可视化工具
├── README.md                         # 本文件
└── report_skeleton.md               # 报告模板
```

---

## 🚀 快速开始

### 1. 安装

```bash
# 创建虚拟环境（推荐）
conda create -n vit_cifar python=3.9
conda activate vit_cifar

# 安装依赖
pip install torch torchvision tqdm matplotlib seaborn scikit-learn
```

**依赖项：**
- Python >= 3.8
- PyTorch >= 1.10
- torchvision >= 0.11
- tqdm, matplotlib, seaborn, scikit-learn, numpy

### 2. 数据集准备

当您首次运行训练脚本时，CIFAR-100 数据集将通过 `torchvision` **自动下载**。它将保存到 `data/` 目录。

### 3. 训练

**使用 Vision Transformer 进行默认训练：**
```bash
python train.py
```

**自定义实验名称：**
```bash
python train.py --exp-name vit_patch4_baseline
```

**覆盖超参数：**
```bash
python train.py --epochs 200 --batch-size 128 --lr 1e-3
```

**从检查点恢复：**
```bash
python train.py --resume experiments/checkpoints/checkpoint_epoch_100.pth
```

### 4. 评估

```bash
python evaluate.py --checkpoint experiments/checkpoints/best.pth
```

**带混淆矩阵：**
```bash
python evaluate.py --checkpoint experiments/checkpoints/best.pth --show-confusion
```

### 5. 可视化

**绘制训练曲线：**
```bash
python visualization.py experiments/logs/vit_cifar100_baseline_metrics.json
```

---

## ⚙️ 配置

所有超参数都在 `configs/config_vit_cifar100.py` 中定义。主要设置：

### 模型架构
```python
model_type = 'vit'          # 'vit' 或 'cnn_baseline'
patch_size = 4              # 4, 8, 或 16
embed_dim = 192             # 嵌入维度
depth = 9                   # Transformer 层数
num_heads = 3               # 注意力头数
use_cnn_stem = True         # 使用 CNN stem 还是纯 patch embedding
pos_encoding_type = 'learnable'  # 'learnable' 或 'sinusoidal'
pool_type = 'cls'           # 'cls' 或 'mean'
```

### 训练设置
```python
num_epochs = 200
batch_size = 128
learning_rate = 1e-3
weight_decay = 0.05
optimizer = 'adamw'
warmup_epochs = 10
```

### 数据增强
```python
use_mixup = True
use_cutmix = True
use_autoaugment = False
use_cutout = True
```

---

## 🔬 消融研究

代码库设计用于促进消融研究。只需修改配置文件来测试不同的配置：

### 1. Patch 大小消融
```python
# 在 configs/config_vit_cifar100.py 中
config.patch_size = 4   # 测试 4, 8, 16
config.exp_name = f"vit_patch{config.patch_size}"
```

### 2. CNN Stem vs 纯 Patch Embedding
```python
config.use_cnn_stem = False  # 或 True
config.exp_name = f"vit_cnn_stem_{config.use_cnn_stem}"
```

### 3. 数据增强影响
```python
# 禁用 Mixup/CutMix
config.use_mixup = False
config.use_cutmix = False
config.exp_name = "vit_no_mixup"
```

### 4. 模型深度/宽度
```python
config.depth = 6          # 尝试 6, 9, 12
config.embed_dim = 384    # 尝试 192, 256, 384
config.exp_name = f"vit_d{config.depth}_dim{config.embed_dim}"
```

### 5. CNN 基线对比
```python
config.model_type = 'cnn_baseline'
config.exp_name = "cnn_baseline"
```

---

## 📊 模型架构细节

### Vision Transformer 组件

1. **Patch Embedding**
   - **线性投影**：直接 Conv2d 投影 patches
   - **CNN Stem**（可选）：分词前的 3 个卷积层
   - 对于 32×32 CIFAR 图像推荐使用 4×4 patch 大小

2. **位置编码**
   - **可学习**：可训练的位置嵌入（默认）
   - **正弦**：固定的 sin/cos 位置编码

3. **Transformer 编码器**
   - 多头自注意力
   - 层归一化（pre-norm）
   - 带 GELU 激活的 MLP
   - 残差连接
   - 随机深度（DropPath）正则化

4. **分类头**
   - **CLS token pooling**（默认）：使用 [CLS] token
   - **全局平均池化**：对所有 patch tokens 取平均

### 默认模型配置
- **输入**：3×32×32 RGB 图像
- **Patch 大小**：4×4（64 个 patches）
- **嵌入维度**：192
- **深度**：9 个 transformer 块
- **注意力头**：3
- **MLP 比率**：4.0
- **参数量**：~1.5M（根据配置变化）

---

## 📈 预期结果

在 CIFAR-100 上从头训练具有挑战性。预期性能：

| 模型 | Top-1 准确率 | Top-5 准确率 | 参数量 |
|-------|-----------|-----------|--------|
| ViT (patch=4, CNN stem) | ~60-65% | ~85-90% | ~1.5M |
| ViT (patch=4, 纯) | ~55-60% | ~80-85% | ~1.5M |
| CNN 基线 | ~65-70% | ~88-92% | ~2M |

**注意**：结果高度依赖于：
- 训练轮数（推荐 200+）
- 数据增强策略
- 超参数调优
- 硬件（GPU 可用性）

---

## 🛠️ 高级用法

### 自定义训练循环

您可以修改 `train.py` 来添加自定义功能：
- 不同的损失函数
- 自定义调度器
- 额外的指标
- TensorBoard 日志

### 扩展模型

要添加新的模型变体：
1. 在 `models/` 中创建新文件
2. 实现您的模型类
3. 将其添加到 `models/vit_cifar.py` 中的 `create_model()`
4. 将 `config.model_type` 设置为您的模型名称

---

## 📝 日志和检查点

### 训练日志
- **控制台输出**：使用 tqdm 的实时进度
- **日志文件**：`experiments/logs/<exp_name>_<timestamp>.log`
- **指标**：`experiments/logs/<exp_name>_metrics.json`

### 检查点
- **最佳模型**：`experiments/checkpoints/best.pth`
- **周期性保存**：`experiments/checkpoints/checkpoint_epoch_<N>.pth`

每个检查点包含：
- 模型状态字典
- 优化器状态
- 轮数
- 最佳准确率
- 完整配置

---

## 🐛 故障排除

**内存不足（OOM）**
- 减小批量大小：`--batch-size 64`
- 减小模型大小：设置 `embed_dim=128` 和 `depth=6`
- 使用梯度累积（需要修改代码）

**训练缓慢**
- 确保 CUDA 可用并正在使用
- 如果 CPU 是瓶颈，减少 `num_workers`
- 使用混合精度训练（需要修改代码）

**准确率低**
- 训练更多轮次（200+）
- 启用强数据增强（Mixup、CutMix）
- 调整学习率和预热
- 尝试 CNN stem 而不是纯 patch embedding

---

## 📚 参考文献

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) (ViT)
- [Training data-efficient image transformers](https://arxiv.org/abs/2012.12877) (DeiT)
- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)
- [CutMix: Regularization Strategy to Train Strong Classifiers](https://arxiv.org/abs/1905.04899)

---

## 👥 贡献

这是一个课程项目。欢迎：
- 尝试不同的架构
- 添加新的增强策略
- 实现注意力可视化
- 尝试不同的训练技术

---

## 📄 许可

本项目用于深度学习课程的教育目的。

---

## 🙏 致谢

- 多伦多大学的 CIFAR-100 数据集
- PyTorch 团队提供的优秀框架
- Vision Transformer 论文作者

---

**祝训练愉快！🚀**
