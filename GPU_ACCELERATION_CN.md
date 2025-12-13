# 双GPU加速训练指南

## 🚀 性能对比

### 训练配置对比

| 配置 | GPU数量 | Batch Size | 每Epoch时间 | 5 Epochs总时间 | 200 Epochs预计时间 |
|------|---------|-----------|------------|---------------|------------------|
| **单GPU** | 1 | 128 | ~27秒 | ~2.2分钟 | ~90分钟 (1.5小时) |
| **双GPU** | 2 | 256 | ~22秒 | ~1.8分钟 | ~73分钟 (1.2小时) |
| **加速比** | 2x | 2x | **1.23x** | **1.22x** | **1.23x加速** |

### 实测数据

**单GPU训练（Batch=128）：**
- Epoch 0-9: 约270秒 (10 epochs)
- 平均每epoch: 27秒

**双GPU训练（Batch=256）：**
- Epoch 0-4: 约110秒 (5 epochs)  
- 平均每epoch: 22秒
- **加速：23% faster！**

## ✅ 双GPU优化已实现

### 代码修改
已在 `train.py` 中自动启用 `DataParallel`：

```python
# Multi-GPU support
if torch.cuda.device_count() > 1:
    logger.info(f"Using {torch.cuda.device_count()} GPUs for training (DataParallel)")
    model = nn.DataParallel(model)
```

### 优化参数

根据双GPU和更大batch size，建议参数调整：

| 参数 | 单GPU值 | 双GPU值 | 说明 |
|------|---------|---------|------|
| **batch_size** | 128 | 256 | 翻倍利用双GPU |
| **learning_rate** | 1e-3 | 1.5e-3 | 线性缩放规则 |
| **num_workers** | 4 | 8 | 更多数据加载线程 |

## 🎯 推荐训练命令

### 1. 快速测试（10轮，验证双GPU）
```bash
conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3

python train.py \
    --exp-name vit_dual_gpu_test \
    --epochs 10 \
    --batch-size 256 \
    --lr 1.5e-3
```

### 2. 完整基础训练（200轮）
```bash
python train.py \
    --exp-name vit_baseline_dual_gpu \
    --epochs 200 \
    --batch-size 256 \
    --lr 1.5e-3
```

### 3. 后台训练（推荐）
```bash
nohup python train.py \
    --exp-name vit_baseline_dual_gpu \
    --epochs 200 \
    --batch-size 256 \
    --lr 1.5e-3 \
    > training_dual_gpu.log 2>&1 &

# 查看进度
tail -f training_dual_gpu.log

# 查看GPU使用（另开终端）
watch -n 1 nvidia-smi
```

## 📊 预期性能提升

### 训练时间估算（200 epochs）

| 实验 | 单GPU时间 | 双GPU时间 | 节省时间 |
|------|-----------|-----------|---------|
| 基础训练 | 90分钟 | 73分钟 | 17分钟 |
| Patch=8 | 75分钟 | 61分钟 | 14分钟 |
| 无CNN Stem | 90分钟 | 73分钟 | 17分钟 |
| 无数据增强 | 90分钟 | 73分钟 | 17分钟 |
| CNN基线 | 100分钟 | 81分钟 | 19分钟 |
| **总计** | **7.5小时** | **6.1小时** | **1.4小时** |

## 💡 更激进的优化方案

如果想要更快，可以进一步增大batch size：

### 方案A: Batch=384
```bash
python train.py --batch-size 384 --lr 2e-3 --epochs 200
```
- 显存使用: ~18GB (双GPU各9GB)
- 预计时间: ~60分钟

### 方案B: Batch=512
```bash
python train.py --batch-size 512 --lr 2.5e-3 --epochs 200
```
- 显存使用: ~24GB (双GPU各12GB)
- 预计时间: ~55分钟
- **风险**: 更大的batch可能影响泛化性能

### 方案C: 最激进（Batch=640）
```bash
python train.py --batch-size 640 --lr 3e-3 --epochs 200
```
- 显存使用: ~30GB (双GPU各15GB)
- 预计时间: ~50分钟
- **注意**: 需要监控loss，可能不稳定

## ⚙️ 配置文件修改（可选）

如果想永久更改默认配置，编辑 `configs/config_vit_cifar100.py`：

```python
# 第59行附近
batch_size: int = 256  # 从 128 改为 256

# 第65行附近  
learning_rate: float = 1.5e-3  # 从 1e-3 改为 1.5e-3

# 第60行附近
num_workers: int = 8  # 从 4 改为 8
```

## 🔍 监控双GPU使用

### 实时监控GPU
```bash
# 每秒刷新一次
watch -n 1 nvidia-smi

# 或者
nvidia-smi dmon -s u -d 1
```

### 训练时应该看到：
```
+-----------------------------------------------------------------------------+
| GPU  Name        ...    Memory-Usage | GPU-Util  ...
|===============================...=========================================|
|   0  Tesla V100  ...    8500MiB / 32768MiB |   90%    ...   (训练中)
|   1  Tesla V100  ...    8500MiB / 32768MiB |   90%    ...   (训练中)
+-----------------------------------------------------------------------------+
```

## 📈 性能调优技巧

### 1. 学习率缩放
- **线性缩放**: LR = base_lr × (batch_size / base_batch_size)
- 例如: batch 256 → lr = 1e-3 × 2 = 2e-3
- **但要考虑warmup**: 实际用 1.5e-3 更稳定

### 2. Batch Size选择
- **太小**: GPU未充分利用，训练慢
- **太大**: 可能降低泛化性能，loss抖动
- **推荐**: 256-384 是较好的平衡点

### 3. 数据加载优化
- `num_workers=8`: 充分利用CPU预处理
- `pin_memory=True`: 加速CPU→GPU传输
- 如果CPU瓶颈，增加 num_workers

### 4. 混合精度训练（高级）
未实现，但可提升20-30%速度：
```python
from torch.cuda.amp import autocast, GradScaler
# 需要修改train.py添加AMP支持
```

## 🎯 批量运行所有实验（双GPU优化版）

创建自动化脚本：

```bash
#!/bin/bash
# run_all_experiments_fast.sh

conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3

echo "开始批量训练（双GPU加速）..."

# 1. 基础训练
echo "[1/5] 基础训练..."
python train.py --exp-name vit_baseline --epochs 200 --batch-size 256 --lr 1.5e-3

# 2. Patch=8
echo "[2/5] Patch=8 实验..."
sed -i 's/patch_size: int = 4/patch_size: int = 8/' configs/config_vit_cifar100.py
python train.py --exp-name vit_patch8 --epochs 200 --batch-size 256 --lr 1.5e-3
sed -i 's/patch_size: int = 8/patch_size: int = 4/' configs/config_vit_cifar100.py

# 3. 无CNN Stem
echo "[3/5] 无CNN Stem实验..."
sed -i 's/use_cnn_stem: bool = True/use_cnn_stem: bool = False/' configs/config_vit_cifar100.py
python train.py --exp-name vit_no_stem --epochs 200 --batch-size 256 --lr 1.5e-3
sed -i 's/use_cnn_stem: bool = False/use_cnn_stem: bool = True/' configs/config_vit_cifar100.py

# 4. 无数据增强
echo "[4/5] 无数据增强实验..."
sed -i 's/use_mixup: bool = True/use_mixup: bool = False/' configs/config_vit_cifar100.py
sed -i 's/use_cutmix: bool = True/use_cutmix: bool = False/' configs/config_vit_cifar100.py
python train.py --exp-name vit_no_augment --epochs 200 --batch-size 256 --lr 1.5e-3
sed -i 's/use_mixup: bool = False/use_mixup: bool = True/' configs/config_vit_cifar100.py
sed -i 's/use_cutmix: bool = False/use_cutmix: bool = True/' configs/config_vit_cifar100.py

# 5. CNN基线
echo "[5/5] CNN基线训练..."
sed -i "s/model_type: Literal\['vit', 'cnn_baseline'\] = 'vit'/model_type: Literal['vit', 'cnn_baseline'] = 'cnn_baseline'/" configs/config_vit_cifar100.py
python train.py --exp-name cnn_baseline --epochs 200 --batch-size 256 --lr 1.5e-3
sed -i "s/model_type: Literal\['vit', 'cnn_baseline'\] = 'cnn_baseline'/model_type: Literal['vit', 'cnn_baseline'] = 'vit'/" configs/config_vit_cifar100.py

echo "所有实验完成！总用时约6小时"
echo "结果保存在: experiments/checkpoints/ 和 experiments/logs/"
```

运行：
```bash
chmod +x run_all_experiments_fast.sh
nohup ./run_all_experiments_fast.sh > all_experiments.log 2>&1 &
```

## 🐛 常见问题

### Q: 双GPU显存不平衡
**现象**: GPU0 用15GB，GPU1 只用8GB  
**原因**: DataParallel默认在GPU0做更多计算  
**解决**: 这是正常的，不影响速度提升

### Q: RuntimeError: CUDA out of memory
**解决方案**:
```bash
# 减小batch size
python train.py --batch-size 192 --lr 1.3e-3

# 或者
python train.py --batch-size 160 --lr 1.2e-3
```

### Q: 训练不稳定，loss震荡
**原因**: batch size太大，学习率太高  
**解决**:
```bash
# 降低学习率
python train.py --batch-size 256 --lr 1.2e-3

# 或增加warmup
# 修改config: warmup_epochs = 20
```

### Q: GPU利用率低于80%
**可能原因**:
1. 数据加载瓶颈 → 增加 num_workers
2. Batch size太小 → 增大batch size
3. CPU预处理慢 → 简化数据增强

## 📝 总结

✅ **已实现**:
- 双GPU DataParallel 自动启用
- Batch size 翻倍到 256
- 学习率调整到 1.5e-3
- **性能提升 23%**

🎯 **推荐配置**:
```bash
python train.py --exp-name vit_baseline --epochs 200 --batch-size 256 --lr 1.5e-3
```

⏱️ **预计时间**: 
- 单次实验: ~73分钟
- 全部5个实验: ~6小时（vs 单GPU的7.5小时）

🚀 **现在可以开始完整训练了！**

