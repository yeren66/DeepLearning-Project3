# 🚀 改进版训练启动指南

## ✅ 所有改进已应用到配置文件

### 📋 改进清单（已完成）

| # | 改进项 | 原值 | 新值 | 预期收益 |
|---|--------|------|------|---------|
| ✅ 1 | **AutoAugment** | False | **True** | +2-4% |
| ✅ 2 | **模型深度** | 9 | **10** | +2-4% |
| ✅ 3 | **嵌入维度** | 192 | **224** | (配合深度) |
| ✅ 4 | **注意力头数** | 3 | **4** | (配合维度) |
| ✅ 5 | **Dropout** | 0.0 | **0.1** | +0.5-1% |
| ✅ 6 | **Attention Dropout** | 0.0 | **0.1** | (配合上) |
| ✅ 7 | **Drop Path** | 0.1 | **0.2** | (加强正则) |
| ✅ 8 | **学习率** | 1e-3/1.5e-3 | **2e-3** | +1-2% |
| ✅ 9 | **Beta2** | 0.999 | **0.95** | (优化器) |
| ✅ 10 | **Warmup轮数** | 10 | **15** | (稳定性) |
| ✅ 11 | **Label Smoothing** | 0.0 | **0.1** | +1-2% |
| ✅ 12 | **Batch Size** | 128 | **256** | (双GPU) |
| ✅ 13 | **Num Workers** | 4 | **8** | (数据加载) |

**参数量变化**: 4.2M → 6.9M (+64%)  
**预期性能提升**: 64% → **70-72%** (+6-8%)

---

## 🚀 立即开始训练

### 方式1：标准训练（推荐）

```bash
# 激活环境
conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3

# 开始训练（前台运行）
python train.py --exp-name vit_improved_v1 --epochs 200

# 预计时间: 85-90分钟（双V100）
```

### 方式2：后台训练（长时间训练推荐）

```bash
# 激活环境
conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3

# 后台运行
nohup python train.py --exp-name vit_improved_v1 --epochs 200 > training_improved.log 2>&1 &

# 获取进程ID
echo $! > training.pid

# 实时查看日志
tail -f training_improved.log

# 监控GPU使用（另开终端）
watch -n 1 nvidia-smi
```

### 方式3：使用改进训练脚本

```bash
# 使用专门的改进训练脚本（包含更详细的日志）
python train_improved.py --exp-name vit_improved_v1 --epochs 200
```

---

## 📊 训练过程监控

### 关键指标检查点

**Epoch 50 (约20分钟):**
- ✅ Test Top-1 应该 > 55%
- ✅ Loss 应该 < 2.5
- ⚠️ 如果 < 53%，可能学习率过高

**Epoch 100 (约40分钟):**
- ✅ Test Top-1 应该 > 63%
- ✅ Loss 应该 < 2.0
- 🎯 此时应该接近或超过原基线64%

**Epoch 150 (约60分钟):**
- ✅ Test Top-1 应该 > 67%
- ✅ Loss 应该 < 1.8
- 🎯 进入高性能区

**Epoch 200 (约85分钟):**
- 🎯 **目标: Test Top-1 > 70%**
- 🎯 Test Top-5 应该 > 90%
- 🏆 如果 > 72%，表现优异！

---

## 🔍 实时监控命令

### 查看训练进度
```bash
# 查看最新日志（实时更新）
tail -f training_improved.log

# 查看最近50行
tail -50 training_improved.log

# 搜索准确率
grep "Test Top-1" training_improved.log | tail -10
```

### 监控GPU使用
```bash
# 每秒刷新
watch -n 1 nvidia-smi

# 查看GPU进程
nvidia-smi pmon -s u -d 1

# 应该看到两个GPU都在90%+使用率
```

### 查看训练进程
```bash
# 查看Python进程
ps aux | grep train.py

# 查看GPU内存使用
nvidia-smi --query-gpu=memory.used --format=csv

# 预期: 每个GPU使用 ~12-16GB (总32GB很充裕)
```

---

## 📁 输出文件位置

训练完成后，检查以下文件：

### 检查点文件
```bash
ls -lh experiments/checkpoints/

# 应该包含:
# - best.pth (最佳模型)
# - checkpoint_epoch_*.pth (每10轮保存)
```

### 训练日志
```bash
ls -lh experiments/logs/

# 应该包含:
# - vit_improved_v1_*.log (训练日志)
# - vit_improved_v1_metrics.json (指标数据)
```

---

## 🎯 预期结果对比

### 配置对比
| 项目 | 基线配置 | 改进配置 | 变化 |
|------|---------|---------|------|
| **模型参数** | 4.2M | 6.9M | +64% |
| **训练时间/epoch** | 22秒 | 25秒 | +14% |
| **AutoAugment** | ❌ | ✅ | 启用 |
| **Label Smoothing** | ❌ | ✅ | 0.1 |
| **Dropout** | 0.0 | 0.1 | 启用 |
| **学习率** | 1.5e-3 | 2e-3 | +33% |

### 性能预期
| 指标 | 基线 | 改进版 | 提升 |
|------|------|--------|------|
| **Test Top-1** | 64% | **70-72%** | **+6-8%** |
| **Test Top-5** | ~87% | **90-92%** | **+3-5%** |
| **训练总时间** | 73分钟 | 85分钟 | +12分钟 |

---

## ⚠️ 可能遇到的问题

### 问题1: CUDA Out of Memory

**症状**: `RuntimeError: CUDA out of memory`

**解决方案**:
```bash
# 方法1: 减小batch size
python train.py --exp-name vit_improved_v1 --epochs 200 --batch-size 192

# 方法2: 减小batch size并调整学习率
python train.py --exp-name vit_improved_v1 --epochs 200 --batch-size 192 --lr 1.8e-3
```

### 问题2: 训练不稳定，Loss震荡

**症状**: Loss上下波动，不平滑下降

**解决方案**:
```bash
# 降低学习率
python train.py --exp-name vit_improved_stable --epochs 200 --lr 1.5e-3

# 或增加warmup
# 修改配置: warmup_epochs = 20
```

### 问题3: 准确率低于预期

**Epoch 100时 < 60%**:
- 检查是否启用了AutoAugment
- 查看GPU利用率是否正常
- 确认双GPU是否都在工作

**解决**: 查看日志中是否有 "Using 2 GPUs for training"

### 问题4: 进程意外终止

**恢复训练**:
```bash
# 从最新检查点恢复
LATEST=$(ls -t experiments/checkpoints/checkpoint_epoch_*.pth | head -1)
python train.py --exp-name vit_improved_v1 --epochs 200 --resume $LATEST
```

---

## 📈 训练完成后的操作

### 1. 评估最佳模型
```bash
python evaluate.py --checkpoint experiments/checkpoints/best.pth
```

### 2. 生成可视化
```bash
python visualization.py experiments/logs/vit_improved_v1_metrics.json
```

### 3. 查看训练曲线
```bash
ls experiments/logs/*.png

# 应该生成:
# - loss_curve.png
# - top1_accuracy_curve.png
# - top5_accuracy_curve.png
# - combined_accuracy.png
```

### 4. 对比基线结果
```bash
# 如果之前训练了基线
python visualization.py experiments/logs/vit_baseline_metrics.json
python visualization.py experiments/logs/vit_improved_v1_metrics.json

# 对比两个JSON文件中的最终准确率
```

---

## 🎓 消融实验建议

训练完成后，如果时间充裕，可以进行消融实验：

### 实验1: AutoAugment的影响
```bash
# 临时关闭AutoAugment
sed -i 's/use_autoaugment: bool = True/use_autoaugment: bool = False/' configs/config_vit_cifar100.py
python train.py --exp-name ablation_no_autoaug --epochs 150
# 改回
sed -i 's/use_autoaugment: bool = False/use_autoaugment: bool = True/' configs/config_vit_cifar100.py
```

### 实验2: 模型容量的影响
```bash
# 使用小模型（基线配置）
sed -i 's/embed_dim: int = 224/embed_dim: int = 192/' configs/config_vit_cifar100.py
sed -i 's/depth: int = 10/depth: int = 9/' configs/config_vit_cifar100.py
sed -i 's/num_heads: int = 4/num_heads: int = 3/' configs/config_vit_cifar100.py
python train.py --exp-name ablation_small_model --epochs 150
# 改回（或重新应用改进）
```

---

## 📊 实验记录模板

训练时记录以下信息用于报告：

```
实验名称: vit_improved_v1
日期: 2025-12-12
配置: 
- 模型: ViT (depth=10, dim=224, heads=4)
- 参数量: 6.9M
- Batch Size: 256 (双GPU)
- 学习率: 2e-3
- AutoAugment: 启用
- Label Smoothing: 0.1

训练结果:
- Epoch 100 准确率: ___%
- Epoch 150 准确率: ___%
- 最终准确率: ___%
- 最佳Top-5: ___%
- 训练时间: ___分钟

与基线对比:
- 基线: 64%
- 改进: ___%
- 提升: +___%

关键发现:
- AutoAugment贡献: 约___%
- 模型容量贡献: 约___%
- 其他改进贡献: 约___%
```

---

## ✅ 快速检查清单

训练前:
- [ ] 已激活PyTorch环境
- [ ] 配置文件已更新（all 13 items ✓）
- [ ] 双GPU可用 (`nvidia-smi`)
- [ ] 磁盘空间充足 (>2GB)

训练中:
- [ ] 双GPU都在工作 (>85% util)
- [ ] Loss正常下降
- [ ] Epoch 100准确率 >63%
- [ ] 无OOM错误

训练后:
- [ ] 最终准确率 >68%
- [ ] 检查点已保存
- [ ] 训练曲线已生成
- [ ] 评估结果已记录

---

## 🎯 成功标准

**基本目标** (必须达到):
- ✅ Top-1准确率 > 68%
- ✅ 训练过程稳定，无异常

**优秀目标** (期望达到):
- 🎯 Top-1准确率 > 70%
- 🎯 Top-5准确率 > 90%

**卓越目标** (如果达到):
- 🏆 Top-1准确率 > 72%
- 🏆 在班级中排名前20%

---

## 📞 需要帮助？

如果遇到问题：

1. 查看日志文件中的错误信息
2. 检查 `training_improved.log`
3. 使用 `nvidia-smi` 确认GPU状态
4. 查看 `TRAINING_STRATEGY_ANALYSIS_CN.md` 的故障排除部分

---

**准备好了吗？立即开始训练！** 🚀

```bash
conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3
python train.py --exp-name vit_improved_v1 --epochs 200
```

**预期结果: 64% → 70%+ 加油！** 💪🎯

