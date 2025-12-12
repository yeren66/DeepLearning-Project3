# 课程项目 3：使用 Vision Transformer 在 CIFAR-100 上进行图像分类

**报告模板**

---

## 1. 标题和团队信息

**项目标题：** 使用 Vision Transformer 在 CIFAR-100 上进行图像分类

**团队成员：**
- 学生 1：[姓名] - [学号] - [贡献]
- 学生 2：[姓名] - [学号] - [贡献]
- 学生 3：[姓名] - [学号] - [贡献]

**课程：** [课程名称和代码]  
**指导老师：** [教师姓名]  
**日期：** [提交日期]

---

## 2. 问题描述

### 2.1 任务概述

使用从头训练的基于 Vision Transformer 的模型在 CIFAR-100 数据集上进行图像分类。

**数据集：**
- **CIFAR-100**：60,000 张 32×32 彩色图像，分为 100 类
  - 训练集：50,000 张图像
  - 测试集：10,000 张图像
  - 每类 600 张图像
  - 100 个细粒度类别（20 个粗粒度类别）

**目标：**
- 从头构建和训练 Vision Transformer (ViT) 模型
- 在测试集上实现有竞争力的 Top-1 和 Top-5 准确率
- 探索架构创新和训练技术
- 进行消融研究以理解模型组件

**约束：**
- ❌ 不允许使用预训练模型或权重
- ✅ 任何基于 transformer 的架构（ViT、Swin、DeiT 等）
- ✅ 允许混合 CNN-Transformer 架构
- ✅ 任何数据增强、优化器和正则化技术

### 2.2 挑战

在像 CIFAR-100 这样的小数据集上从头训练 vision transformer 面临几个挑战：

1. **训练数据有限**（50K 图像）相比 ImageNet（1.2M 图像）
2. **图像分辨率小**（32×32）- 需要仔细选择 patch 大小
3. **过拟合风险** - transformer 具有高容量
4. **训练稳定性** - transformer 对初始化和学习率敏感

---

## 3. 模型设计和原理

### 3.1 架构概述

[提供模型架构的高层描述]

**关键设计决策：**

1. **Patch Embedding 策略**
   - [ ] 纯线性 patch embedding
   - [ ] Transformer 前的 CNN stem
   - **选择：** [解释您的选择和理由]

2. **Patch 大小选择**
   - 测试的 patch 大小：[例如，4, 8, 16]
   - **最终选择：** [例如，4×4 patches]
   - **理由：** [为什么这个 patch 大小对 32×32 图像最有效]

3. **模型容量**
   - 嵌入维度：[例如，192]
   - Transformer 层数：[例如，9]
   - 注意力头数：[例如，3]
   - 总参数量：[例如，~1.5M]
   - **理由：** [在容量和过拟合风险之间取得平衡]

4. **位置编码**
   - [ ] 可学习的位置嵌入
   - [ ] 正弦位置编码
   - **选择：** [解释]

5. **池化策略**
   - [ ] CLS token 池化
   - [ ] 全局平均池化
   - **选择：** [解释]

### 3.2 架构图

[在此插入架构图]

```
示例结构：
输入 (3×32×32)
    ↓
[Patch Embedding 或 CNN Stem]
    ↓
Patch Tokens (N×D) + CLS Token
    ↓
位置编码
    ↓
[Transformer Block 1]
├─ 多头自注意力
├─ 层归一化
├─ MLP
└─ 残差连接
    ↓
[Transformer Block 2]
    ...
    ↓
[Transformer Block N]
    ↓
层归一化
    ↓
[池化：CLS 或 Mean]
    ↓
分类头
    ↓
输出 (100 类)
```

### 3.3 创新和改进

[描述相对于基线 ViT 的任何创新或改进]

1. **创新 1：** [例如，混合 CNN-Transformer]
   - 描述：[是什么]
   - 动机：[为什么添加它]
   - 预期收益：[希望获得什么]

2. **创新 2：** [例如，随机深度]
   - 描述：[...]
   - 动机：[...]
   - 预期收益：[...]

3. **创新 3：** [例如，自定义注意力机制]
   - 描述：[...]
   - 动机：[...]
   - 预期收益：[...]

---

## 4. 实现细节

### 4.1 训练配置

**优化器：**
- 类型：[例如，AdamW]
- 学习率：[例如，1e-3]
- 权重衰减：[例如，0.05]
- Betas：[例如，(0.9, 0.999)]
- 梯度裁剪：[例如，1.0]

**学习率调度：**
- 类型：[例如，带线性预热的余弦退火]
- 预热轮数：[例如，10]
- 最小学习率：[例如，1e-6]
- 总轮数：[例如，200]

**批量大小：** [例如，128]

### 4.2 数据增强

**训练增强：**
- [x] 带填充的随机裁剪
- [x] 随机水平翻转
- [x] 归一化（CIFAR-100 均值/标准差）
- [x] Mixup (α = [值])
- [x] CutMix (α = [值])
- [ ] AutoAugment / RandAugment
- [x] Random Erasing / Cutout

**测试增强：**
- 中心裁剪（如果有）
- 仅归一化

**理由：** [解释为什么选择这些增强策略]

### 4.3 正则化

- **Dropout 率：** [例如，0.0]
- **注意力 dropout：** [例如，0.0]
- **随机深度 (DropPath)：** [例如，0.1]
- **权重衰减：** [例如，0.05]
- **Mixup/CutMix 概率：** [例如，0.5]

### 4.4 训练环境

- **硬件：** [例如，NVIDIA RTX 3090 24GB]
- **框架：** PyTorch [版本]
- **训练时间：** [例如，200 轮约 12 小时]
- **运行次数：** [例如，使用不同种子运行 3 次]

---

## 5. 实验结果

### 5.1 主要结果

**最终测试集性能：**

| 指标 | 值 |
|--------|-------|
| 测试 Top-1 准确率 | [X.XX%] |
| 测试 Top-5 准确率 | [X.XX%] |
| 测试损失 | [X.XXXX] |
| 总参数量 | [X.XXM] |

**训练曲线：**

[在此插入训练/验证损失曲线]
![损失曲线](experiments/logs/vit_cifar100_baseline_loss_curve.png)

[在此插入 Top-1 准确率曲线]
![Top-1 准确率](experiments/logs/vit_cifar100_baseline_top1_accuracy_curve.png)

[在此插入 Top-5 准确率曲线]
![Top-5 准确率](experiments/logs/vit_cifar100_baseline_top5_accuracy_curve.png)

**观察：**
- [描述训练行为、收敛速度、过拟合迹象等]
- [评论方法的有效性]

### 5.2 消融研究

#### 5.2.1 Patch 大小消融

**实验：** 使用相同架构比较不同的 patch 大小（4, 8, 16）。

| Patch 大小 | Patches 数 | Top-1 准确率 | Top-5 准确率 | 备注 |
|------------|---------|-----------|-----------|-------|
| 4×4 | 64 | [XX.X%] | [XX.X%] | [更细粒度] |
| 8×8 | 16 | [XX.X%] | [XX.X%] | [更少的 tokens] |
| 16×16 | 4 | [XX.X%] | [XX.X%] | [非常少的 tokens] |

**分析：** [解释哪个 patch 大小效果最好以及原因]

---

#### 5.2.2 CNN Stem vs 纯 Patch Embedding

**实验：** 比较 CNN stem 和纯线性 patch 投影。

| Embedding 类型 | Top-1 准确率 | Top-5 准确率 | 参数量 | 备注 |
|----------------|-----------|-----------|--------|-------|
| 纯线性 | [XX.X%] | [XX.X%] | [X.XXM] | [更简单] |
| CNN Stem | [XX.X%] | [XX.X%] | [X.XXM] | [更多归纳偏置] |

**分析：** [解释 CNN stem 的影响]

---

#### 5.2.3 数据增强影响

**实验：** 消融不同的增强策略。

| 增强方式 | Top-1 准确率 | Top-5 准确率 | 备注 |
|--------------|-----------|-----------|-------|
| 仅基础增强 | [XX.X%] | [XX.X%] | [裁剪 + 翻转] |
| + Cutout | [XX.X%] | [XX.X%] | [随机擦除] |
| + Mixup/CutMix | [XX.X%] | [XX.X%] | [最佳性能] |

**分析：** [解释强数据增强的重要性]

---

#### 5.2.4 模型深度/宽度变化

**实验：** 改变模型容量。

| 配置 | 深度 | 嵌入维度 | 参数量 | Top-1 准确率 | 备注 |
|---------------|-------|-----------|--------|-----------|-------|
| 小 | 6 | 128 | [X.XXM] | [XX.X%] | [欠拟合？] |
| 中 | 9 | 192 | [X.XXM] | [XX.X%] | [最佳平衡] |
| 大 | 12 | 256 | [X.XXM] | [XX.X%] | [过拟合？] |

**分析：** [讨论容量与过拟合的权衡]

---

#### 5.2.5 与 CNN 基线的比较

**实验：** 比较 ViT 与可比的 CNN。

| 模型 | 架构 | 参数量 | Top-1 准确率 | Top-5 准确率 |
|-------|-------------|--------|-----------|-----------|
| CNN 基线 | ResNet 风格 | [X.XXM] | [XX.X%] | [XX.X%] |
| Vision Transformer | ViT | [X.XXM] | [XX.X%] | [XX.X%] |

**分析：** [比较 ViT 和 CNN 性能，讨论归纳偏置]

---

### 5.3 额外分析

#### 5.3.1 注意力可视化

[可选：包含注意力图可视化]

![注意力图](experiments/attention_visualization.png)

**观察：** [模型学习到了什么模式？]

---

#### 5.3.2 每类性能

[可选：分析哪些类别容易/困难]

**Top 5 准确率最高的类别：**
1. [类别名称] - [XX.X%]
2. [类别名称] - [XX.X%]
3. [类别名称] - [XX.X%]
4. [类别名称] - [XX.X%]
5. [类别名称] - [XX.X%]

**Top 5 准确率最低的类别：**
1. [类别名称] - [XX.X%]
2. [类别名称] - [XX.X%]
3. [类别名称] - [XX.X%]
4. [类别名称] - [XX.X%]
5. [类别名称] - [XX.X%]

**分析：** [为什么某些类别更难？]

---

#### 5.3.3 混淆矩阵

[可选：包含混淆矩阵以进行详细分析]

![混淆矩阵](experiments/confusion_matrix.png)

**观察：** [常见的误分类，混淆的相似类别]

---

## 6. 讨论

### 6.1 主要发现

1. **发现 1：** [例如，CNN stem 显著提高性能]
   - [详细解释]

2. **发现 2：** [例如，小 patch 大小对 CIFAR-100 至关重要]
   - [详细解释]

3. **发现 3：** [例如，强数据增强对训练稳定性至关重要]
   - [详细解释]

### 6.2 遇到的挑战

1. **挑战 1：** [例如，早期训练不稳定]
   - **解决方案：** [例如，添加预热期]

2. **挑战 2：** [例如，150 轮后过拟合]
   - **解决方案：** [例如，增加权重衰减和随机深度]

3. **挑战 3：** [...]
   - **解决方案：** [...]

### 6.3 局限性

- [例如，有限的计算资源阻止了更大的模型]
- [例如，训练时间限制了超参数搜索]
- [例如，可以从更长的训练中受益（300+ 轮）]

### 6.4 未来工作

- [例如，从更大模型实现知识蒸馏]
- [例如，尝试分层 vision transformer（类 Swin）]
- [例如，尝试掩码图像建模预训练]
- [例如，应用于其他数据集（CIFAR-10、Tiny ImageNet）]

---

## 7. 结论

[总结您的工作、主要成果和经验教训]

**总结：**
- 成功从头在 CIFAR-100 上实现并训练了 Vision Transformer
- 通过 [关键技术] 实现了 [XX.X%] Top-1 准确率
- 进行了全面的消融研究，揭示了 [关键见解]
- 表明 [关于小数据集上 ViT 的主要结论]

**经验教训：**
- [教训 1]
- [教训 2]
- [教训 3]

---

## 8. 团队贡献声明

| 团队成员 | 贡献 | 百分比 |
|-------------|---------------|------------|
| [姓名 1] | [模型架构设计、transformer 块实现、CNN 基线] | [33.3%] |
| [姓名 2] | [数据管道、增强策略、训练循环实现] | [33.3%] |
| [姓名 3] | [评估脚本、可视化工具、消融实验] | [33.3%] |

**详细贡献：**

**[姓名 1]：**
- [具体贡献 1]
- [具体贡献 2]
- [具体贡献 3]

**[姓名 2]：**
- [具体贡献 1]
- [具体贡献 2]
- [具体贡献 3]

**[姓名 3]：**
- [具体贡献 1]
- [具体贡献 2]
- [具体贡献 3]

---

## 9. 参考文献

[1] Dosovitskiy, A., et al. (2020). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." *ICLR 2021*.

[2] Touvron, H., et al. (2021). "Training data-efficient image transformers & distillation through attention." *ICML 2021*.

[3] Liu, Z., et al. (2021). "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows." *ICCV 2021*.

[4] Zhang, H., et al. (2017). "mixup: Beyond Empirical Risk Minimization." *ICLR 2018*.

[5] Yun, S., et al. (2019). "CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features." *ICCV 2019*.

[6] Huang, G., et al. (2016). "Deep Networks with Stochastic Depth." *ECCV 2016*.

[7] Krizhevsky, A., & Hinton, G. (2009). "Learning multiple layers of features from tiny images." *Technical Report*.

[根据需要添加更多参考文献]

---

## 10. 附录

### A. 代码仓库

**GitHub/代码链接：** [如果适用，填写 URL]

**文件结构：**
```
[代码组织的简要概述]
```

### B. 训练日志

**训练输出示例：**
```
[包含显示轮数、损失、准确率进展的训练日志片段]

Epoch 0/200 - LR: 0.000100
Epoch 0/200: 100%|██████████| 391/391 [00:45<00:00, 8.52it/s, loss=4.234, top1=5.43, top5=15.67, lr=0.0001]
Epoch 0: Train Loss: 4.2340, Train Top-1: 5.43%, Test Loss: 3.9876, Test Top-1: 8.92%, Test Top-5: 23.45%

...

Epoch 199/200 - LR: 0.000001
Epoch 199/200: 100%|██████████| 391/391 [00:42<00:00, 9.21it/s, loss=0.234, top1=62.34, top5=87.21, lr=1e-06]
Epoch 199: Train Loss: 0.2340, Train Top-1: 92.34%, Test Loss: 1.2345, Test Top-1: 62.34%, Test Top-5: 87.21%
```

### C. 超参数设置

**完整配置：**
```python
# 来自 configs/config_vit_cifar100.py
model_type = 'vit'
patch_size = 4
embed_dim = 192
depth = 9
num_heads = 3
mlp_ratio = 4.0
drop_path_rate = 0.1
use_cnn_stem = True
pos_encoding_type = 'learnable'
pool_type = 'cls'

num_epochs = 200
batch_size = 128
learning_rate = 1e-3
weight_decay = 0.05
warmup_epochs = 10

use_mixup = True
use_cutmix = True
mixup_alpha = 0.8
cutmix_alpha = 1.0
```

### D. 额外图表

[包含任何额外的图表、可视化或截图]

**图 D.1：** [描述]
![图](path/to/figure.png)

**图 D.2：** [描述]
![图](path/to/figure.png)

---

**报告结束**
