# Vision Transformer CIFAR-100 项目 - 分阶段执行指南

## 📋 项目概述

本项目实现了一个从头训练的Vision Transformer (ViT)模型，用于CIFAR-100图像分类任务。
项目已完全实现，包含完整的训练、评估和可视化流程。

---

## 🎯 执行计划总览

### ✅ 阶段1: 环境准备（约10分钟）
- 安装Python依赖
- 验证环境配置
- 运行测试脚本

### 🔵 阶段2: 基础训练（约2-4小时，取决于硬件）
- 运行默认ViT配置
- 建立性能基线
- 预期准确率：60-65%

### 🔬 阶段3-5: 消融实验（每个约2-3小时）
- **实验1**: Patch大小对比（4×4 vs 8×8）
- **实验2**: CNN Stem影响分析（有/无对比）
- **实验3**: 数据增强效果（Mixup/CutMix on/off）

### 📊 阶段6: CNN基线对比（约2-3小时）
- 训练CNN ResNet风格模型
- 与ViT对比

### 📈 阶段7: 结果分析（约30分钟）
- 评估所有模型
- 生成对比图表
- 编写实验报告

---

## 📦 阶段1: 环境准备（详细步骤）

### 1.1 检查Python版本

```bash
python3 --version
# 需要: Python >= 3.6 (推荐 3.8+)
```

### 1.2 升级pip（推荐）

```bash
python3 -m pip install --upgrade pip
```

### 1.3 安装PyTorch

**选项A: CPU版本（快速，适合测试）**
```bash
pip3 install torch==1.10.0 torchvision==0.11.0 --index-url https://download.pytorch.org/whl/cpu
```

**选项B: GPU版本（推荐，训练快10-50倍）**
```bash
# CUDA 11.3
pip3 install torch==1.10.0+cu113 torchvision==0.11.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113

# 或 CUDA 10.2
pip3 install torch==1.10.0+cu102 torchvision==0.11.0+cu102 --extra-index-url https://download.pytorch.org/whl/cu102
```

### 1.4 安装其他依赖

```bash
cd /root/sy/DeepLearning-Project3
pip3 install -r requirements.txt
```

### 1.5 验证安装

```bash
python3 test_setup.py
```

**预期输出:**
```
✓ All imports successful
✓ Model created successfully
✓ Forward pass successful
✓ Dataset loaded successfully
✓ CNN baseline created successfully
✓ All tests passed!
```

---

## 🚀 阶段2: 基础训练

### 2.1 快速测试训练（5个epoch）

```bash
python3 train.py --exp-name vit_test --epochs 5 --batch-size 64
```

**用途**: 验证训练流程正常工作（约5-10分钟）

### 2.2 完整基础训练（推荐配置）

```bash
python3 train.py --exp-name vit_baseline --epochs 200 --batch-size 128
```

**训练时间估算:**
- GPU (NVIDIA V100/A100): ~2-3小时
- GPU (GTX 1080Ti/RTX 2080): ~4-6小时
- CPU: ~40-60小时（不推荐）

**预期结果:**
- 训练集准确率: 75-85%
- 测试集准确率: 60-65%
- Top-5准确率: 85-90%

### 2.3 监控训练进度

训练时会实时显示：
```
Epoch 1/200: 100%|████████| 391/391 [01:23<00:00]
loss: 3.2145, top1: 25.34%, top5: 52.18%, lr: 0.000100

Epoch 1: Train Loss: 3.2145, Train Top-1: 25.34%, 
Test Loss: 2.8932, Test Top-1: 31.25%, Test Top-5: 58.42%
```

### 2.4 查看保存的文件

训练完成后：
```bash
ls experiments/checkpoints/  # 模型检查点
ls experiments/logs/          # 训练日志
```

---

## 🔬 阶段3: 消融实验1 - Patch大小对比

### 实验目的
比较不同patch大小对模型性能的影响

### 3.1 训练 Patch=4 模型（已在阶段2完成）

基线模型使用patch_size=4

### 3.2 训练 Patch=8 模型

**修改配置文件** `configs/config_vit_cifar100.py`:

```python
# 第35行附近，修改:
patch_size: int = 8  # 从 4 改为 8
```

**运行训练:**
```bash
python3 train.py --exp-name vit_patch8 --epochs 200
```

### 3.3 预期对比结果

| Patch大小 | Top-1准确率 | Top-5准确率 | 参数量 |
|----------|-----------|-----------|-------|
| 4×4      | 60-65%    | 85-90%    | ~1.5M |
| 8×8      | 50-58%    | 78-85%    | ~1.2M |

**分析**: 较小的patch能捕获更多细节，CIFAR-100图像仅32×32，patch=4更优。

---

## 🔬 阶段4: 消融实验2 - CNN Stem影响

### 实验目的
验证CNN stem对纯patch embedding的改进效果

### 4.1 训练无CNN Stem模型

**修改配置文件** `configs/config_vit_cifar100.py`:

```python
# 第50行附近，修改:
use_cnn_stem: bool = False  # 从 True 改为 False
patch_size: int = 4  # 确保改回 4
```

**运行训练:**
```bash
python3 train.py --exp-name vit_no_stem --epochs 200
```

### 4.2 预期对比结果

| 配置 | Top-1准确率 | 说明 |
|------|-----------|------|
| 有CNN Stem | 60-65% | 先用卷积提取局部特征 |
| 无CNN Stem | 55-60% | 纯patch embedding |

**分析**: CNN stem提供归纳偏置，帮助小数据集训练

---

## 🔬 阶段5: 消融实验3 - 数据增强对比

### 实验目的
量化Mixup/CutMix对模型泛化能力的提升

### 5.1 训练无Mixup/CutMix模型

**修改配置文件** `configs/config_vit_cifar100.py`:

```python
# 第89-90行附近，修改:
use_mixup: bool = False   # 从 True 改为 False
use_cutmix: bool = False  # 从 True 改为 False
use_cnn_stem: bool = True # 确保改回 True
```

**运行训练:**
```bash
python3 train.py --exp-name vit_no_augment --epochs 200
```

### 5.2 预期对比结果

| 配置 | Top-1准确率 | 过拟合程度 |
|------|-----------|----------|
| 有Mixup/CutMix | 60-65% | 低 |
| 无Mixup/CutMix | 50-55% | 高 |

**分析**: 强数据增强是从头训练小数据集的关键

---

## 📊 阶段6: CNN基线对比

### 实验目的
与传统CNN架构对比，验证ViT在小数据集上的表现

### 6.1 训练CNN基线

**修改配置文件** `configs/config_vit_cifar100.py`:

```python
# 第31行附近，修改:
model_type: Literal['vit', 'cnn_baseline'] = 'cnn_baseline'  # 从 'vit' 改为 'cnn_baseline'

# 恢复其他设置为默认值:
use_mixup: bool = True
use_cutmix: bool = True
```

**运行训练:**
```bash
python3 train.py --exp-name cnn_baseline --epochs 200
```

### 6.2 预期对比结果

| 模型类型 | Top-1准确率 | Top-5准确率 | 参数量 |
|---------|-----------|-----------|-------|
| ViT (patch=4, CNN stem) | 60-65% | 85-90% | ~1.5M |
| CNN ResNet风格 | 65-72% | 88-92% | ~2M |

**分析**: CNN在小数据集上仍有优势，但ViT展示了Transformer在视觉任务的潜力

---

## 📈 阶段7: 结果评估和可视化

### 7.1 评估单个模型

```bash
python3 evaluate.py --checkpoint experiments/checkpoints/best.pth
```

### 7.2 生成混淆矩阵

```bash
python3 evaluate.py --checkpoint experiments/checkpoints/best.pth --show-confusion
```

### 7.3 绘制训练曲线

```bash
python3 visualization.py experiments/logs/vit_baseline_metrics.json
```

输出文件:
- `training_curves.png` - Loss和准确率曲线
- `loss_curves.png` - 训练/验证loss对比
- `accuracy_curves.png` - Top-1/Top-5准确率

### 7.4 对比所有实验结果

创建总结表格：

| 实验 | 配置 | Top-1 | Top-5 | 参数 |
|------|------|-------|-------|------|
| 基线 | ViT patch=4, CNN stem, Mixup | 62.5% | 87.3% | 1.5M |
| 实验1 | ViT patch=8 | 54.2% | 81.5% | 1.2M |
| 实验2 | ViT no stem | 57.8% | 83.9% | 1.5M |
| 实验3 | ViT no augment | 52.1% | 79.6% | 1.5M |
| CNN基线 | ResNet风格 | 68.4% | 90.2% | 2.0M |

---

## 🛠️ 实用技巧

### 快速训练（用于调试）

```bash
# 只训练10个epoch快速测试
python3 train.py --exp-name quick_test --epochs 10 --batch-size 64
```

### 从检查点恢复训练

```bash
python3 train.py --resume experiments/checkpoints/checkpoint_epoch_100.pth
```

### 调整学习率

```bash
python3 train.py --exp-name vit_lr_test --lr 5e-4 --epochs 200
```

### 减小批量大小（内存不足时）

```bash
python3 train.py --batch-size 64 --epochs 200
```

---

## ⚠️ 常见问题

### Q1: CUDA out of memory 错误

**解决方案:**
```bash
# 减小批量大小
python3 train.py --batch-size 64  # 或 32

# 或在配置文件中减小模型大小
embed_dim = 128  # 从 192 减小
depth = 6        # 从 9 减小
```

### Q2: 训练速度太慢

**解决方案:**
- 确保使用GPU: `python3 -c "import torch; print(torch.cuda.is_available())"`
- 减少num_workers: 在配置文件设置 `num_workers = 2`
- 使用混合精度训练（需修改代码）

### Q3: 准确率太低

**可能原因:**
- 训练轮数不够（至少150-200 epochs）
- 学习率不合适
- 数据增强太弱或太强
- 模型配置不当

**调试建议:**
```bash
# 检查是否过拟合
cat experiments/logs/vit_baseline_*.log | grep "Epoch"

# 如果训练集准确率高但测试集低 -> 过拟合，加强正则化
# 如果两者都低 -> 欠拟合，增加模型容量或训练时间
```

### Q4: 如何并行运行多个实验

```bash
# 使用nohup后台运行
nohup python3 train.py --exp-name exp1 > exp1.log 2>&1 &
nohup python3 train.py --exp-name exp2 > exp2.log 2>&1 &

# 查看进程
ps aux | grep train.py

# 查看日志
tail -f exp1.log
```

---

## 📝 实验报告建议

### 关键内容

1. **模型架构图** - 绘制ViT结构
2. **训练曲线** - 所有实验的loss和准确率
3. **对比表格** - 不同配置的定量结果
4. **消融研究分析** - 每个组件的影响
5. **混淆矩阵** - 分析易混淆类别
6. **计算成本** - 训练时间、参数量、FLOPs

### 讨论要点

- 为什么ViT在小数据集上表现不如CNN？
- CNN stem的作用机制是什么？
- Mixup/CutMix如何帮助泛化？
- 如何进一步改进ViT在CIFAR-100上的性能？

---

## 🎓 进阶实验（可选）

### 实验A: 模型深度/宽度研究

```python
# 配置文件修改
depth = 12           # 从 9 增加到 12
embed_dim = 256      # 从 192 增加到 256
```

### 实验B: 不同位置编码

```python
pos_encoding_type = 'sinusoidal'  # 从 'learnable' 改为 'sinusoidal'
```

### 实验C: 不同池化方式

```python
pool_type = 'mean'  # 从 'cls' 改为 'mean'
```

### 实验D: 学习率调度对比

修改 `utils.py` 中的调度器，测试不同策略

---

## 📚 参考资源

- **ViT原论文**: [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- **DeiT论文**: [Training data-efficient image transformers](https://arxiv.org/abs/2012.12877)
- **Mixup论文**: [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)

---

## ✅ 执行清单

- [ ] 安装所有依赖
- [ ] 运行test_setup.py验证
- [ ] 完成5 epoch快速测试
- [ ] 基础训练（200 epochs）
- [ ] Patch大小消融（patch=8）
- [ ] CNN stem消融（no stem）
- [ ] 数据增强消融（no mixup）
- [ ] CNN基线训练
- [ ] 评估所有模型
- [ ] 生成可视化图表
- [ ] 编写实验报告

---

**预计总时间**: 12-20小时（取决于硬件和并行程度）

**祝实验顺利！如有问题请查看日志文件或README文档。** 🚀

