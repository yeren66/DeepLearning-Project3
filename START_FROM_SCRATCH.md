# 从头开始完整执行方案

## 🎯 目标

从零开始完成整个实验项目，包括：
1. 清理旧数据（可选）
2. 训练主模型
3. 运行消融实验
4. 分析结果并生成图表
5. 编写报告
6. 打包提交

**预计总时间**: 12-15小时  
**预期成绩**: 85-95分

---

## 📋 执行前检查

### 环境确认
```bash
# 1. 检查Python环境
conda activate PyTorch-2.3.1
python --version  # 应该是 3.10.0

# 2. 检查GPU
nvidia-smi
# 应该看到2个Tesla V100

# 3. 检查项目目录
cd /root/sy/DeepLearning-Project3
ls
```

### 配置确认
```bash
# 验证配置正确
python verify_improvements.py

# 应该显示:
# ✅ 所有改进配置正确！
# ✅ CUDA可用: 是
# ✅ GPU数量: 2
```

---

## 🗂️ 第0步: 清理旧数据（可选）

如果你想完全从头开始，清理之前的实验数据：

```bash
cd /root/sy/DeepLearning-Project3

# 备份当前数据（如果需要）
mkdir -p backup_$(date +%Y%m%d_%H%M%S)
cp -r experiments/checkpoints backup_*/checkpoints_backup 2>/dev/null || true
cp -r experiments/logs backup_*/logs_backup 2>/dev/null || true

# 清理实验数据
rm -rf experiments/checkpoints/*
rm -rf experiments/logs/*
rm -rf experiments/figures/*

# 重新创建目录结构
mkdir -p experiments/checkpoints
mkdir -p experiments/logs
mkdir -p experiments/figures

echo "✓ 清理完成，从零开始！"
```

**注意**: 
- 数据集（data/目录）不需要删除，会自动使用
- 代码文件不需要动

---

## 📝 第1步: 训练主模型（完整改进版）

### 任务1.1: 确认配置

当前配置应该是改进版本：
```python
# 关键参数确认
embed_dim = 224      # ✓
depth = 10           # ✓
num_heads = 4        # ✓
use_autoaugment = True  # ✓
drop_rate = 0.1      # ✓
learning_rate = 2e-3  # ✓
batch_size = 256     # ✓
```

### 任务1.2: 开始训练

**选项A: 完整训练（200轮，推荐）**
```bash
cd /root/sy/DeepLearning-Project3
conda activate PyTorch-2.3.1

# 前台运行（可以看到实时输出）
python train.py --exp-name vit_improved_main --epochs 200 --batch-size 256 --lr 2e-3

# 或后台运行（推荐）
nohup python train.py --exp-name vit_improved_main --epochs 200 --batch-size 256 --lr 2e-3 > training_main.log 2>&1 &

# 记录进程ID
echo $! > training_main.pid

# 实时监控
tail -f training_main.log
```

**预计时间**: 约3-3.5小时 (200 epochs, 双V100)

**选项B: 快速训练（70轮，更快）**
```bash
# 如果想快速完成
python train.py --exp-name vit_improved_main --epochs 70 --batch-size 256 --lr 2e-3
```

**预计时间**: 约1-1.5小时 (70 epochs)

### 任务1.3: 监控训练进度

```bash
# 方法1: 实时查看日志
tail -f training_main.log

# 方法2: 监控GPU使用
watch -n 5 nvidia-smi

# 方法3: 查看进程
ps aux | grep train.py

# 方法4: 检查生成的文件
ls -lh experiments/checkpoints/
ls -lh experiments/logs/
```

**关键检查点**:
- Epoch 20: Top-1 应该 > 40%
- Epoch 50: Top-1 应该 > 55%
- Epoch 100: Top-1 应该 > 63%
- Epoch 150: Top-1 应该 > 66%
- Epoch 200: Top-1 应该 > 67%

### 任务1.4: 验证训练完成

```bash
# 检查是否生成了best.pth
ls -lh experiments/checkpoints/best.pth

# 检查metrics文件
ls -lh experiments/logs/vit_improved_main_metrics.json

# 查看最终结果
tail -20 training_main.log | grep "Best"
```

**预期输出**:
```
Training completed! Best test accuracy: XX.XX%
Best Validation Accuracy: XX.XX% at Epoch XX
```

---

## 📊 第2步: 生成主模型可视化

### 任务2.1: 生成训练曲线

```bash
cd /root/sy/DeepLearning-Project3
conda activate PyTorch-2.3.1

# 生成所有训练曲线图
python visualization.py experiments/logs/vit_improved_main_metrics.json

# 检查生成的图片
ls -lh experiments/logs/*.png
```

**生成的图片**:
- `vit_improved_main_loss_curve.png` - Loss曲线
- `vit_improved_main_top1_accuracy_curve.png` - Top-1准确率
- `vit_improved_main_top5_accuracy_curve.png` - Top-5准确率
- `vit_improved_main_combined_accuracy.png` - 综合曲线

### 任务2.2: 评估模型性能

```bash
# 评估最佳模型
python evaluate.py --checkpoint experiments/checkpoints/best.pth

# 生成混淆矩阵
python evaluate.py --checkpoint experiments/checkpoints/best.pth --show-confusion
```

### 任务2.3: 整理图片

```bash
# 创建figures目录
mkdir -p experiments/figures

# 移动图片
mv experiments/logs/*.png experiments/figures/

# 检查
ls -lh experiments/figures/
```

---

## 🔬 第3步: 运行消融实验（5组对比）

现在开始运行5组消融实验来验证各组件的贡献。

### 任务3.1: 实验A - 基线模型

**配置**: 小模型 + 无AutoAugment + 无增强Dropout

```bash
cd /root/sy/DeepLearning-Project3

# 备份当前配置
cp configs/config_vit_cifar100.py configs/config_vit_cifar100_main.py

# 修改为基线配置
cat > configs/config_vit_cifar100_baseline.py << 'EOF'
# 只需修改以下参数，其他保持不变
embed_dim = 192
depth = 9
num_heads = 3
use_autoaugment = False
drop_rate = 0.0
attn_drop_rate = 0.0
drop_path_rate = 0.1
learning_rate = 1.5e-3
EOF

# 手动修改config_vit_cifar100.py
# 或使用sed命令:
sed -i 's/embed_dim: int = 224/embed_dim: int = 192/' configs/config_vit_cifar100.py
sed -i 's/depth: int = 10/depth: int = 9/' configs/config_vit_cifar100.py
sed -i 's/num_heads: int = 4/num_heads: int = 3/' configs/config_vit_cifar100.py
sed -i 's/use_autoaugment: bool = True/use_autoaugment: bool = False/' configs/config_vit_cifar100.py
sed -i 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' configs/config_vit_cifar100.py
sed -i 's/learning_rate: float = 2e-3/learning_rate: float = 1.5e-3/' configs/config_vit_cifar100.py

# 训练基线模型（100轮足够看趋势）
python train.py --exp-name ablation_baseline --epochs 100

# 恢复主配置
cp configs/config_vit_cifar100_main.py configs/config_vit_cifar100.py

echo "✓ 实验A完成"
```

**预期**: Top-1 约60-62%

---

### 任务3.2: 实验B - 基线 + AutoAugment

**配置**: 小模型 + **启用AutoAugment** + 无增强Dropout

```bash
# 修改配置
sed -i 's/embed_dim: int = 224/embed_dim: int = 192/' configs/config_vit_cifar100.py
sed -i 's/depth: int = 10/depth: int = 9/' configs/config_vit_cifar100.py
sed -i 's/num_heads: int = 4/num_heads: int = 3/' configs/config_vit_cifar100.py
sed -i 's/use_autoaugment: bool = True/use_autoaugment: bool = True/' configs/config_vit_cifar100.py  # 保持True
sed -i 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' configs/config_vit_cifar100.py
sed -i 's/learning_rate: float = 2e-3/learning_rate: float = 1.5e-3/' configs/config_vit_cifar100.py

# 训练
python train.py --exp-name ablation_autoaug --epochs 100

# 恢复
cp configs/config_vit_cifar100_main.py configs/config_vit_cifar100.py

echo "✓ 实验B完成"
```

**预期**: Top-1 约63-65% (+3-4% vs 基线)

---

### 任务3.3: 实验C - 基线 + 大模型

**配置**: **大模型** + 无AutoAugment + 无增强Dropout

```bash
# 修改配置（大模型但无AutoAugment）
sed -i 's/embed_dim: int = 224/embed_dim: int = 224/' configs/config_vit_cifar100.py  # 保持224
sed -i 's/depth: int = 10/depth: int = 10/' configs/config_vit_cifar100.py  # 保持10
sed -i 's/num_heads: int = 4/num_heads: int = 4/' configs/config_vit_cifar100.py  # 保持4
sed -i 's/use_autoaugment: bool = True/use_autoaugment: bool = False/' configs/config_vit_cifar100.py
sed -i 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' configs/config_vit_cifar100.py
sed -i 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' configs/config_vit_cifar100.py

# 训练
python train.py --exp-name ablation_large_model --epochs 100 --lr 2e-3

# 恢复
cp configs/config_vit_cifar100_main.py configs/config_vit_cifar100.py

echo "✓ 实验C完成"
```

**预期**: Top-1 约63-65% (+3-4% vs 基线)

---

### 任务3.4: 实验D - 完整模型但无CNN Stem

**配置**: 完整配置但**禁用CNN Stem**

```bash
# 只修改CNN Stem
sed -i 's/use_cnn_stem: bool = True/use_cnn_stem: bool = False/' configs/config_vit_cifar100.py

# 训练
python train.py --exp-name ablation_no_cnn_stem --epochs 100 --lr 2e-3

# 恢复
sed -i 's/use_cnn_stem: bool = False/use_cnn_stem: bool = True/' configs/config_vit_cifar100.py

echo "✓ 实验D完成"
```

**预期**: Top-1 约62-64% (比完整模型低3-5%)

---

### 任务3.5: 实验E - CNN基线

**配置**: ResNet风格CNN

```bash
# 修改模型类型
sed -i "s/model_type.*'vit'/model_type: Literal['vit', 'cnn_baseline'] = 'cnn_baseline'/" configs/config_vit_cifar100.py

# 训练
python train.py --exp-name ablation_cnn_baseline --epochs 100 --lr 2e-3

# 恢复
sed -i "s/model_type.*'cnn_baseline'/model_type: Literal['vit', 'cnn_baseline'] = 'vit'/" configs/config_vit_cifar100.py
cp configs/config_vit_cifar100_main.py configs/config_vit_cifar100.py

echo "✓ 实验E完成"
```

**预期**: Top-1 约68-72%

---

### 任务3.6: 或使用自动化脚本（推荐）

如果手动太繁琐，使用自动化脚本一次性运行所有实验：

```bash
cd /root/sy/DeepLearning-Project3

# 后台运行所有消融实验
nohup ./run_ablation_studies.sh > ablation_all.log 2>&1 &
echo $! > ablation.pid

# 监控进度
tail -f ablation_all.log

# 查看GPU状态
watch -n 10 nvidia-smi
```

**预计时间**: 
- 串行运行: 约7-8小时 (5个实验 × 1.5小时)
- 如果有办法并行: 约2-3小时

---

## 📈 第4步: 分析结果并生成图表

### 任务4.1: 等待所有实验完成

```bash
# 检查完成度
ls experiments/logs/*_metrics.json | wc -l
# 应该有6个文件: 1个主模型 + 5个消融实验

# 列出所有实验
ls experiments/logs/ | grep metrics
```

**应该有**:
- `vit_improved_main_metrics.json` ✓
- `ablation_baseline_metrics.json` ✓
- `ablation_autoaug_metrics.json` ✓
- `ablation_large_model_metrics.json` ✓
- `ablation_no_cnn_stem_metrics.json` ✓
- `ablation_cnn_baseline_metrics.json` ✓

### 任务4.2: 运行自动分析

```bash
cd /root/sy/DeepLearning-Project3
conda activate PyTorch-2.3.1

# 运行分析脚本
python analyze_ablation_results.py
```

**自动生成**:
1. `experiments/figures/ablation_comparison.png` - 4张训练曲线对比子图
2. `experiments/figures/component_contribution.png` - 各组件贡献柱状图
3. `experiments/figures/results_table.tex` - LaTeX表格
4. `experiments/figures/results_table.md` - Markdown表格
5. `experiments/figures/all_results.json` - 所有结果JSON

### 任务4.3: 为每个实验生成单独曲线

```bash
# 为每个消融实验生成独立的训练曲线
for exp in ablation_baseline ablation_autoaug ablation_large_model ablation_no_cnn_stem ablation_cnn_baseline; do
    if [ -f "experiments/logs/${exp}_metrics.json" ]; then
        python visualization.py experiments/logs/${exp}_metrics.json
    fi
done

# 整理所有图片到figures目录
mv experiments/logs/*.png experiments/figures/ 2>/dev/null || true
```

### 任务4.4: 提取关键数据

```bash
# 创建数据提取脚本
cat > extract_all_results.py << 'EOF'
#!/usr/bin/env python3
import json
import os

experiments = {
    'vit_improved_main': '完整改进模型',
    'ablation_baseline': '基线模型 (小+无AutoAug)',
    'ablation_autoaug': '基线 + AutoAugment',
    'ablation_large_model': '基线 + 大模型',
    'ablation_no_cnn_stem': '完整 - CNN Stem',
    'ablation_cnn_baseline': 'CNN基线'
}

print("="*90)
print("所有实验结果汇总")
print("="*90)
print(f"{'实验名称':<30} | {'最佳Top-1':<12} | {'最佳Top-5':<12} | {'最佳Epoch':<10} | {'提升':<10}")
print("-"*90)

baseline_top1 = None
for exp_name, display_name in experiments.items():
    metrics_file = f'experiments/logs/{exp_name}_metrics.json'
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        top1 = max(metrics['val_top1'])
        top5 = max(metrics['val_top5']) if 'val_top5' in metrics else 0
        best_epoch = metrics['val_top1'].index(top1)
        
        # 计算相对基线的提升
        if '基线模型' in display_name:
            baseline_top1 = top1
            improvement = "-"
        elif baseline_top1:
            improvement = f"+{top1-baseline_top1:.2f}%"
        else:
            improvement = "-"
        
        print(f"{display_name:<30} | {top1:>10.2f}% | {top5:>10.2f}% | {best_epoch:>10} | {improvement:<10}")
    else:
        print(f"{display_name:<30} | {'未完成':<10} | {'未完成':<10} | {'-':<10} | {'-':<10}")

print("="*90)
EOF

python extract_all_results.py > experiments/figures/results_summary.txt
cat experiments/figures/results_summary.txt
```

---

## 📝 第5步: 编写实验报告

### 任务5.1: 使用报告模板

```bash
# 复制模板作为工作版本
cp REPORT_TEMPLATE_CN.md my_report.md
```

### 任务5.2: 填写数据（团队分工）

打开 `my_report.md`，填写以下内容：

#### 必填项清单:

**基本信息**:
- [ ] 团队成员姓名（第1页）
- [ ] 提交日期

**第6节 - 实验结果**:
- [ ] 主模型最终准确率（从training_main.log获取）
- [ ] 消融实验对比表（从results_summary.txt复制）
- [ ] 插入图片路径
  - [ ] `![训练曲线](experiments/figures/vit_improved_main_combined_accuracy.png)`
  - [ ] `![消融对比](experiments/figures/ablation_comparison.png)`
  - [ ] `![组件贡献](experiments/figures/component_contribution.png)`

**第7节 - 分析讨论**:
- [ ] 为什么混合架构有效（对比有/无CNN Stem的数据）
- [ ] AutoAugment的贡献（对比基线和+AutoAug的数据）
- [ ] 模型容量的影响（对比小模型和大模型）

**第9节 - 团队分工**:
- [ ] 5位成员的具体工作内容
- [ ] 贡献比例（加起来100%）
- [ ] 工作时间线

**附录**:
- [ ] 训练日志截图（从training_main.log截取）
- [ ] 终端截图

### 任务5.3: 团队分工建议

| 成员 | 负责章节 | 时间 |
|------|---------|------|
| 成员1 | 第3节(模型设计) | 1小时 |
| 成员2 | 第4节(训练策略) | 1小时 |
| 成员3 | 第5节(实验设置) | 30分钟 |
| 成员4 | **第6-7节(结果+分析)** | 2小时 |
| 成员5 | 第1-2,8-9节+整合 | 1.5小时 |

**总计**: 每人约1-2小时

### 任务5.4: 生成PDF

```bash
# 如果使用Markdown
# 安装pandoc（如果没有）
# sudo apt install pandoc texlive-xelatex

# 生成PDF
pandoc my_report.md -o report.pdf \
  --pdf-engine=xelatex \
  -V geometry:margin=1in \
  -V fontsize=11pt

# 或使用Word/LaTeX等工具手动转换
```

---

## 📦 第6步: 打包提交

### 任务6.1: 运行打包脚本

```bash
cd /root/sy/DeepLearning-Project3

# 自动打包
./prepare_submission.sh
```

### 任务6.2: 添加报告PDF

```bash
# 复制报告到提交目录
cp report.pdf submission/

# 如果有其他补充材料
cp presentation.pptx submission/ 2>/dev/null || true
```

### 任务6.3: 重新打包

```bash
cd submission
zip -r ../ViT_CIFAR100_Project_Final.zip *
cd ..

# 检查压缩包
ls -lh ViT_CIFAR100_Project_Final.zip
unzip -l ViT_CIFAR100_Project_Final.zip | head -30
```

### 任务6.4: 最终检查

**提交前检查清单**:

```bash
# 1. 验证代码可运行
cd submission/code
python train.py --exp-name final_test --epochs 2

# 2. 检查文件完整性
cd ..
find . -type f | sort

# 应该包含:
# ./code/*.py
# ./code/configs/*.py
# ./code/models/*.py
# ./figures/*.png (至少10张)
# ./results/*.json (6个metrics文件)
# ./report.pdf
# ./README.md

# 3. 检查报告
# - 打开report.pdf确认可读
# - 所有图片显示正常
# - 无XX.X%占位符

# 4. 检查文件大小
du -sh ../ViT_CIFAR100_Project_Final.zip
# 应该 < 100MB（通常30-50MB）
```

---

## ⏱️ 完整时间线（建议2-3天）

### Day 1 - 主模型训练

**上午 9:00-12:00**
```
09:00 | 第0步: 清理旧数据（可选，15分钟）
09:15 | 第1步: 启动主模型训练（200轮，后台运行）
09:30 | 第2步: 生成主模型可视化（30分钟）
10:00 | 开始编写报告第1-5节（2小时）
```

**下午 12:00-18:00**
```
12:00 | 午休
14:00 | 继续完善报告
15:00 | 检查主模型训练进度（应该完成~60%）
16:00 | 准备消融实验配置
18:00 | 主模型应该训练完成
```

**晚上 18:00-22:00**
```
18:00 | 第3步: 启动消融实验（后台运行）
18:30 | 继续完善报告
20:00 | 休息
22:00 | 检查消融实验进度
```

---

### Day 2 - 消融实验与分析

**上午 8:00-12:00**
```
08:00 | 检查消融实验（应该完成3-4个）
09:00 | 等待所有实验完成
10:00 | 第4步: 分析结果（1小时）
11:00 | 生成所有图表
```

**下午 12:00-18:00**
```
12:00 | 午休
14:00 | 第5步: 填写报告第6-7节（实验结果+分析）
16:00 | 插入所有图表
17:00 | 完善团队分工部分
18:00 | 报告初稿完成
```

---

### Day 3 - 报告完善与提交

**上午 9:00-12:00**
```
09:00 | 团队审阅报告
10:00 | 修改完善
11:00 | 生成PDF
```

**下午 12:00-16:00**
```
12:00 | 午休
14:00 | 第6步: 打包提交
15:00 | 最终检查
16:00 | 提交！🎉
```

---

## 🎯 预期成果

完成后你将拥有：

### 实验数据
- ✅ 1个主模型 (67-68%)
- ✅ 5组消融实验
- ✅ 6个metrics.json文件
- ✅ 15+张高质量图表

### 分析结果
- ✅ 训练曲线对比图
- ✅ 组件贡献分析
- ✅ 结果对比表格
- ✅ 定量分析数据

### 报告文档
- ✅ 12页实验报告
- ✅ 完整的消融分析
- ✅ 深入的讨论
- ✅ 清晰的团队分工

### 提交包
- ✅ 规范的代码结构
- ✅ 完整的README
- ✅ 所有图表和数据
- ✅ PDF格式报告

### 预期成绩
- **保守**: 85-88分
- **预期**: 88-92分
- **优秀**: 92-95分

---

## 🚨 常见问题

### Q1: 训练被中断怎么办？
```bash
# 从检查点恢复
python train.py --resume experiments/checkpoints/checkpoint_epoch_XX.pth \
  --exp-name vit_improved_main --epochs 200
```

### Q2: 某个消融实验失败？
```bash
# 单独重跑
python train.py --exp-name ablation_XXX --epochs 100

# 或调整超参数重试
```

### Q3: GPU内存不足？
```bash
# 减小batch size
python train.py --batch-size 192  # 或 128
```

### Q4: 时间不够完成所有实验？
**方案A**: 减少轮数到50
```bash
python train.py --epochs 50  # 足够看趋势
```

**方案B**: 只做3个最关键的消融
- 基线
- 完整模型
- CNN基线

### Q5: 报告写不完？
- 使用提供的模板（80%可用）
- 重点完成第6节（实验结果）
- 其他章节可适当简化

---

## ✅ 执行检查点

### Checkpoint 1: 主模型训练开始后1小时
```bash
tail -50 training_main.log
# 应该看到 Epoch 15-20左右
# Top-1 应该 > 35%
```

### Checkpoint 2: 主模型训练完成
```bash
ls experiments/checkpoints/best.pth
ls experiments/logs/vit_improved_main_metrics.json
tail -20 training_main.log | grep "Best"
```

### Checkpoint 3: 消融实验完成
```bash
ls experiments/logs/*metrics.json | wc -l
# 应该 = 6
```

### Checkpoint 4: 图表生成完成
```bash
ls experiments/figures/*.png | wc -l
# 应该 > 10
```

### Checkpoint 5: 报告完成
```
- 无XX.X%占位符 ✓
- 所有图片已插入 ✓
- 团队分工已填写 ✓
- 已生成PDF ✓
```

---

## 🚀 立即开始！

### 第一条命令：

```bash
cd /root/sy/DeepLearning-Project3
conda activate PyTorch-2.3.1

# 验证环境
python verify_improvements.py

# 开始训练主模型（后台运行）
nohup python train.py --exp-name vit_improved_main --epochs 200 --batch-size 256 --lr 2e-3 > training_main.log 2>&1 &

# 记录进程ID
echo $! > training_main.pid

# 监控训练
tail -f training_main.log
```

### 同时进行：

开始编写报告的前5节（不依赖实验数据）：
```bash
cp REPORT_TEMPLATE_CN.md my_report.md
# 用编辑器打开 my_report.md 开始填写
```

---

**祝实验顺利！你一定能取得优秀成绩！** 🚀🎯🏆

