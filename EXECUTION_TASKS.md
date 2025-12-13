# 项目完整执行任务清单

## 📋 总览

**当前状态**: 主模型训练完成 (67.57%)  
**目标**: 完成消融实验 → 分析结果 → 生成图表 → 编写报告 → 提交  
**预计总时间**: 10-12小时  
**执行人数**: 5人（可并行）

---

## 🎯 任务分解（按优先级）

### 阶段1: 补充实验数据 (6-8小时) - **最高优先级**

### 阶段2: 结果分析与可视化 (1-2小时)

### 阶段3: 报告撰写 (3-4小时)

### 阶段4: 最终打包提交 (1小时)

---

## 📊 详细任务清单

### ═══════════════════════════════════════
### 阶段1: 补充实验数据
### ═══════════════════════════════════════

#### 任务1.1: 为主模型生成完整可视化 ⭐⭐⭐⭐⭐
**负责人**: 成员4 或 5  
**时间**: 30分钟  
**优先级**: 立即执行

**步骤**:
```bash
conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3

# 1. 生成训练曲线
python visualization.py experiments/logs/vit_improved_v1_metrics.json

# 2. 评估模型并生成混淆矩阵
python evaluate.py --checkpoint experiments/checkpoints/best.pth --show-confusion

# 3. 创建figures目录
mkdir -p experiments/figures

# 4. 整理生成的图片
mv experiments/logs/*.png experiments/figures/ 2>/dev/null || true
```

**预期输出**:
- `vit_improved_v1_loss_curve.png`
- `vit_improved_v1_top1_accuracy_curve.png`
- `vit_improved_v1_top5_accuracy_curve.png`
- `vit_improved_v1_combined_accuracy.png`
- `confusion_matrix.png` (如果生成)

**检查点**:
```bash
ls -lh experiments/figures/
# 应该有4-5张图片
```

---

#### 任务1.2: 运行消融实验组 ⭐⭐⭐⭐⭐
**负责人**: 成员1 + 成员3 (监控)  
**时间**: 6-8小时  
**优先级**: 并行启动

我们需要5组对比实验：

##### 实验A: 基线配置 (小模型 + 无AutoAugment)
**目的**: 建立性能下限  
**预期**: 60-62%

```bash
# 修改配置
cd /root/sy/DeepLearning-Project3
cp configs/config_vit_cifar100.py configs/config_backup.py

# 调整为基线配置
python << 'PYTHON_END'
import sys
sys.path.append('.')
from configs.config_vit_cifar100 import config

# 修改配置文件内容
config_text = open('configs/config_vit_cifar100.py', 'r').read()
config_text = config_text.replace('embed_dim: int = 224', 'embed_dim: int = 192')
config_text = config_text.replace('depth: int = 10', 'depth: int = 9')
config_text = config_text.replace('num_heads: int = 4', 'num_heads: int = 3')
config_text = config_text.replace('use_autoaugment: bool = True', 'use_autoaugment: bool = False')
config_text = config_text.replace('drop_rate: float = 0.1', 'drop_rate: float = 0.0')
config_text = config_text.replace('attn_drop_rate: float = 0.1', 'attn_drop_rate: float = 0.0')
config_text = config_text.replace('drop_path_rate: float = 0.2', 'drop_path_rate: float = 0.1')
with open('configs/config_vit_cifar100.py', 'w') as f:
    f.write(config_text)
PYTHON_END

# 运行训练
python train.py --exp-name ablation_baseline --epochs 100 --lr 1.5e-3

# 恢复配置
cp configs/config_backup.py configs/config_vit_cifar100.py
```

**检查点**:
```bash
# 检查生成的文件
ls experiments/checkpoints/best.pth
ls experiments/logs/ablation_baseline_metrics.json
```

---

##### 实验B: 基线 + AutoAugment
**目的**: 验证AutoAugment的贡献  
**预期**: 63-65% (+3-4%)

```bash
# 只启用AutoAugment，其他保持基线
python train.py --exp-name ablation_with_autoaug --epochs 100 --lr 1.5e-3
# (需要先修改配置开启AutoAugment)
```

---

##### 实验C: 基线 + 大模型
**目的**: 验证模型容量的贡献  
**预期**: 63-65% (+3-4%)

```bash
# 大模型但无AutoAugment
python train.py --exp-name ablation_large_model --epochs 100 --lr 2e-3
```

---

##### 实验D: 完整模型但无CNN Stem
**目的**: 验证CNN Stem的重要性  
**预期**: 62-64% (比完整模型低3-5%)

```bash
# 修改配置
sed -i 's/use_cnn_stem: bool = True/use_cnn_stem: bool = False/' configs/config_vit_cifar100.py

python train.py --exp-name ablation_no_cnn_stem --epochs 100 --lr 2e-3

# 恢复
sed -i 's/use_cnn_stem: bool = False/use_cnn_stem: bool = True/' configs/config_vit_cifar100.py
```

---

##### 实验E: CNN基线
**目的**: 与传统CNN对比  
**预期**: 68-72%

```bash
# 修改配置
sed -i "s/model_type: Literal\['vit', 'cnn_baseline'\] = 'vit'/model_type: Literal['vit', 'cnn_baseline'] = 'cnn_baseline'/" configs/config_vit_cifar100.py

python train.py --exp-name ablation_cnn_baseline --epochs 100 --lr 2e-3

# 恢复
sed -i "s/model_type: Literal\['vit', 'cnn_baseline'\] = 'cnn_baseline'/model_type: Literal['vit', 'cnn_baseline'] = 'vit'/" configs/config_vit_cifar100.py
```

---

#### 任务1.3: 使用自动化脚本（推荐）
**如果手动太繁琐，使用自动化脚本**:

```bash
# 一键运行所有消融实验
nohup ./run_ablation_studies.sh > ablation_all.log 2>&1 &

# 监控进度
tail -f ablation_all.log

# 查看GPU状态
watch -n 5 nvidia-smi
```

**预期时间线**:
- 每个实验: 约1.5小时 (100 epochs)
- 5个实验串行: 约7.5小时
- 如果有多GPU可并行: 约2-3小时

**检查完成**:
```bash
# 检查所有实验是否完成
ls experiments/logs/ | grep ablation

# 应该有:
# ablation_baseline_metrics.json
# ablation_with_autoaug_metrics.json
# ablation_large_model_metrics.json
# ablation_no_cnn_stem_metrics.json
# ablation_cnn_baseline_metrics.json
```

---

### ═══════════════════════════════════════
### 阶段2: 结果分析与可视化
### ═══════════════════════════════════════

#### 任务2.1: 运行自动分析脚本 ⭐⭐⭐⭐⭐
**负责人**: 成员4  
**时间**: 10分钟  
**前置条件**: 消融实验完成

```bash
cd /root/sy/DeepLearning-Project3

# 运行分析脚本
python analyze_ablation_results.py
```

**生成的文件**:
1. `experiments/figures/ablation_comparison.png` - 4张子图对比
2. `experiments/figures/component_contribution.png` - 组件贡献柱状图
3. `experiments/figures/results_table.tex` - LaTeX表格
4. `experiments/figures/results_table.md` - Markdown表格

**检查输出**:
```bash
ls -lh experiments/figures/
cat experiments/figures/results_table.md
```

---

#### 任务2.2: 生成补充可视化 ⭐⭐⭐⭐
**负责人**: 成员4  
**时间**: 20分钟

```bash
# 为每个消融实验生成单独的曲线图
for exp in ablation_baseline ablation_with_autoaug ablation_large_model ablation_no_cnn_stem ablation_cnn_baseline; do
    if [ -f "experiments/logs/${exp}_metrics.json" ]; then
        python visualization.py experiments/logs/${exp}_metrics.json
        echo "Generated plots for $exp"
    fi
done

# 整理到figures目录
mv experiments/logs/*ablation*.png experiments/figures/ 2>/dev/null || true
```

---

#### 任务2.3: 提取关键数据 ⭐⭐⭐⭐
**负责人**: 成员4  
**时间**: 15分钟

创建数据提取脚本:

```bash
cat > extract_results.py << 'EOF'
#!/usr/bin/env python3
import json
import os

experiments = {
    'vit_improved_v1': '完整改进模型',
    'ablation_baseline': '基线模型',
    'ablation_with_autoaug': '+AutoAugment',
    'ablation_large_model': '+大模型',
    'ablation_no_cnn_stem': '无CNN Stem',
    'ablation_cnn_baseline': 'CNN基线'
}

print("="*80)
print("实验结果汇总")
print("="*80)
print(f"{'实验名称':<25} | {'最佳Top-1':<12} | {'最佳Top-5':<12} | {'最佳Epoch':<10}")
print("-"*80)

results_dict = {}
for exp_name, display_name in experiments.items():
    metrics_file = f'experiments/logs/{exp_name}_metrics.json'
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        top1 = max(metrics['val_top1'])
        top5 = max(metrics['val_top5']) if 'val_top5' in metrics else 0
        best_epoch = metrics['val_top1'].index(top1)
        print(f"{display_name:<25} | {top1:>10.2f}% | {top5:>10.2f}% | {best_epoch:>10}")
        results_dict[exp_name] = {'top1': top1, 'top5': top5, 'epoch': best_epoch}

print("="*80)

# 保存为JSON
with open('experiments/figures/all_results.json', 'w') as f:
    json.dump(results_dict, f, indent=4, ensure_ascii=False)
print("\n结果已保存到: experiments/figures/all_results.json")
EOF

python extract_results.py
```

**输出示例**:
```
================================================================================
实验结果汇总
================================================================================
实验名称                      | 最佳Top-1    | 最佳Top-5    | 最佳Epoch
--------------------------------------------------------------------------------
完整改进模型                  |     67.57% |     90.61% |         69
基线模型                      |     60.23% |     84.15% |         95
+AutoAugment                  |     63.45% |     87.20% |         92
+大模型                       |     63.78% |     87.50% |         90
无CNN Stem                    |     63.12% |     86.80% |         88
CNN基线                       |     69.34% |     91.25% |         85
================================================================================
```

---

#### 任务2.4: 截取训练日志 ⭐⭐⭐
**负责人**: 成员5  
**时间**: 10分钟

```bash
mkdir -p submission/logs

# 截取主模型的关键日志
head -100 experiments/logs/vit_improved_v1_*.log > submission/logs/training_start.txt
tail -100 experiments/logs/vit_improved_v1_*.log > submission/logs/training_end.txt

# 截取关键的训练epoch
grep "Epoch.*:" experiments/logs/vit_improved_v1_*.log | head -20 > submission/logs/training_progress.txt
grep "Best" experiments/logs/vit_improved_v1_*.log > submission/logs/best_results.txt
```

---

### ═══════════════════════════════════════
### 阶段3: 报告撰写
### ═══════════════════════════════════════

#### 任务3.1: 分配撰写任务 ⭐⭐⭐⭐⭐
**时间**: 3-4小时（并行）

**分工方案**:

| 章节 | 负责人 | 时间 | 内容 |
|------|--------|------|------|
| **第1-2节** | 成员5 | 30分钟 | 引言、相关工作（已有模板） |
| **第3节** | 成员1 | 1小时 | 模型设计（强调创新点） |
| **第4节** | 成员2 | 1小时 | 训练策略（数据增强详述） |
| **第5节** | 成员3 | 30分钟 | 实验设置（环境配置） |
| **第6节** | 成员4 | 1.5小时 | **实验结果**（核心章节） |
| **第7节** | 成员1+4 | 1小时 | 分析讨论（深度分析） |
| **第8节** | 成员5 | 30分钟 | 结论 |
| **第9节** | 全员 | 30分钟 | 团队分工（集体确认） |
| **第10节** | 成员5 | 20分钟 | 参考文献 |
| **附录** | 成员4+5 | 30分钟 | 插入图表和截图 |

---

#### 任务3.2: 第6节（实验结果）详细指南 ⭐⭐⭐⭐⭐
**负责人**: 成员4  
**关键章节，需特别仔细**

**需要包含的内容**:

1. **主要结果表格**:
```markdown
| 指标 | 数值 |
|------|------|
| Top-1 Accuracy | 67.57% |
| Top-5 Accuracy | 90.61% |
| 最佳Epoch | 69 |
| 训练时间 | ~25分钟 (70 epochs) |
| 参数量 | 6.3M |
```

2. **消融实验对比表** (从extract_results.py获取):
```markdown
| 实验配置 | Top-1 | Top-5 | 提升 |
|---------|-------|-------|------|
| 基线 | XX.X% | XX.X% | - |
| +AutoAugment | XX.X% | XX.X% | +X.X% |
| +大模型 | XX.X% | XX.X% | +X.X% |
| **完整模型** | **67.57%** | **90.61%** | **+X.X%** |
| CNN基线 | XX.X% | XX.X% | 参考 |
```

3. **插入图片**:
```markdown
**训练曲线对比**:
![](../experiments/figures/ablation_comparison.png)

**组件贡献分析**:
![](../experiments/figures/component_contribution.png)

**主模型训练过程**:
![](../experiments/figures/vit_improved_v1_combined_accuracy.png)
```

---

#### 任务3.3: 第7节（分析讨论）要点 ⭐⭐⭐⭐⭐
**负责人**: 成员1 + 成员4

**必须讨论的3个问题**:

1. **为什么混合架构有效？**
   - 理论: CNN提供归纳偏置
   - 证据: 有CNN Stem vs 无CNN Stem的对比数据

2. **数据增强的重要性**
   - AutoAugment的贡献: +X.X%
   - Mixup/CutMix的作用
   - 小数据集必需品

3. **模型容量的权衡**
   - 太小: 欠拟合
   - 适中: 最佳平衡
   - 太大: 过拟合风险

**使用数据支撑每个观点！**

---

#### 任务3.4: 报告格式化与检查 ⭐⭐⭐⭐
**负责人**: 成员5  
**时间**: 1小时

**检查清单**:
- [ ] 所有XX.X%已填入实际数据
- [ ] 所有[插入图片]已替换为实际图片
- [ ] 图片路径正确，可以显示
- [ ] 表格格式工整
- [ ] 参考文献完整
- [ ] 团队分工详细
- [ ] 无拼写错误
- [ ] 页码、标题格式统一

**生成PDF**:
```bash
# 如果使用Markdown写的
pandoc REPORT_TEMPLATE_CN.md -o report.pdf --pdf-engine=xelatex

# 或使用LaTeX/Word等工具
```

---

### ═══════════════════════════════════════
### 阶段4: 最终打包提交
### ═══════════════════════════════════════

#### 任务4.1: 运行打包脚本 ⭐⭐⭐⭐⭐
**负责人**: 成员5  
**时间**: 10分钟

```bash
cd /root/sy/DeepLearning-Project3

# 运行自动打包
./prepare_submission.sh
```

**生成内容**:
- `submission/` 目录
- `ViT_CIFAR100_Project_YYYYMMDD.zip` 压缩包

---

#### 任务4.2: 添加报告PDF ⭐⭐⭐⭐⭐
**负责人**: 成员5  
**时间**: 5分钟

```bash
# 将生成的报告PDF复制到提交目录
cp report.pdf submission/

# 重新打包
cd submission
zip -r ../ViT_CIFAR100_Project_Final.zip *
cd ..
```

---

#### 任务4.3: 最终检查 ⭐⭐⭐⭐⭐
**负责人**: 全员  
**时间**: 30分钟

**提交前检查清单**:

```bash
# 1. 验证代码可运行
cd submission/code
python train.py --exp-name test --epochs 2

# 2. 检查文件完整性
cd ..
ls -R

# 应该包含:
# ├── code/
# │   ├── configs/
# │   ├── models/
# │   ├── *.py
# ├── figures/
# │   ├── *.png
# ├── results/
# │   ├── *.json
# ├── report.pdf
# ├── README.md
# └── QUICK_START.txt

# 3. 检查报告
# - 打开report.pdf确认可读
# - 确认图片显示正常
# - 确认数据无XX.X%占位符

# 4. 检查文件大小
du -sh ../ViT_CIFAR100_Project_Final.zip
# 应该 < 100MB
```

---

## 🕐 时间规划（2天方案）

### Day 1 - 实验日

**上午 8:00-12:00 (4小时)**
- 任务1.1: 生成主模型可视化 (30min)
- 任务1.2-1.3: 启动消融实验 (30min设置)
- 任务3.1: 开始编写报告第1-5节 (3小时)

**中午 12:00-14:00**
- 午休 + 检查实验进度

**下午 14:00-18:00 (4小时)**
- 继续编写报告
- 监控实验进度
- 准备图表

**晚上 18:00-22:00 (4小时)**
- 确保实验完成
- 如未完成，继续等待
- 完善报告其他章节

---

### Day 2 - 分析报告日

**上午 8:00-10:00 (2小时)**
- 任务2.1-2.3: 分析结果、生成图表 (1小时)
- 任务2.4: 提取数据 (30min)
- 任务3.2: 填写实验结果章节 (30min)

**上午 10:00-12:00 (2小时)**
- 任务3.3: 编写分析讨论 (1.5小时)
- 任务3.4: 报告格式化 (30min)

**中午 12:00-14:00**
- 午休 + 报告初稿审阅

**下午 14:00-16:00 (2小时)**
- 报告修改完善
- 生成PDF
- 团队内部审阅

**下午 16:00-17:00 (1小时)**
- 任务4.1-4.2: 打包提交
- 任务4.3: 最终检查

**下午 17:00**
- 🎉 提交完成！

---

## 📊 并行任务分配

可以让团队成员并行工作：

| 时间段 | 成员1 | 成员2 | 成员3 | 成员4 | 成员5 |
|--------|-------|-------|-------|-------|-------|
| **Day1上午** | 监控实验 | 写第4节 | 写第5节 | 准备图表 | 写第1-2节 |
| **Day1下午** | 写第3节 | 完善第4节 | 继续监控 | 检查实验 | 整理文档 |
| **Day1晚上** | 等实验 | 等实验 | 等实验 | 等实验 | 完善报告 |
| **Day2上午** | 协助分析 | 准备附录 | 检查代码 | **分析结果** | 整合报告 |
| **Day2下午** | 写第7节 | 审阅报告 | 审阅报告 | 完善图表 | **打包提交** |

---

## ✅ 关键检查点

### Checkpoint 1: 实验启动后2小时
```bash
# 检查是否正常运行
tail experiments/logs/ablation_baseline_*.log
# 应该看到正在训练的进度条
```

### Checkpoint 2: 实验完成后
```bash
# 检查所有实验结果
ls experiments/logs/ablation*.json | wc -l
# 应该有5个文件
```

### Checkpoint 3: 图表生成后
```bash
# 检查图表质量
ls experiments/figures/*.png | wc -l
# 应该有10+张图片
```

### Checkpoint 4: 报告初稿完成
```
- 无XX.X%占位符
- 所有图片已插入
- 团队分工已填写
```

### Checkpoint 5: 提交前
```
- 代码可运行 ✓
- 报告PDF完整 ✓
- 压缩包<100MB ✓
- 所有文件在submission/ ✓
```

---

## 🚨 风险预案

### 风险1: 消融实验时间过长
**解决**: 
- 减少到50 epochs
- 只跑3个最关键的实验
- 使用已有的70轮主模型数据

### 风险2: 某个实验失败
**解决**:
- 分析日志找原因
- 调整超参数重跑
- 在报告中说明失败尝试

### 风险3: 报告写不完
**解决**:
- 使用提供的模板，只需填空
- 重点完成第6节（实验结果）
- 其他章节可适当简化

### 风险4: 图表不够美观
**解决**:
- 使用提供的自动化脚本
- 生成的图表已经是高质量的
- 必要时用PPT/PS美化

---

## 💡 效率提升技巧

### 1. 使用自动化脚本
```bash
# 一条命令完成所有消融实验
./run_ablation_studies.sh

# 一条命令生成所有图表
python analyze_ablation_results.py
```

### 2. 并行编写报告
- 不等实验完成，先写不依赖数据的章节
- 第3-5节可以先写
- 第6-7节留空等数据

### 3. 使用提供的模板
- `REPORT_TEMPLATE_CN.md` 已经是完整报告
- 80%内容可直接使用
- 只需填入数据和插入图片

### 4. 分工协作
- 5人同时工作
- 通过文档共享实时更新
- 最后由1人整合

---

## 📞 遇到问题怎么办？

### 技术问题
- 查看 `SUBMISSION_GUIDE_CN.md`
- 查看 `TRAINING_STRATEGY_ANALYSIS_CN.md`
- 运行 `verify_improvements.py` 检查配置

### 实验问题
- 查看日志: `tail experiments/logs/*.log`
- 检查GPU: `nvidia-smi`
- 降低batch_size如遇OOM

### 报告问题
- 参考 `REPORT_TEMPLATE_CN.md`
- 重点完成第6节（实验结果）
- 图表可以用自动脚本生成

---

## 🎯 立即开始！

### 第一步（现在就执行）:

```bash
# 1. 生成主模型图表
conda activate PyTorch-2.3.1
cd /root/sy/DeepLearning-Project3
python visualization.py experiments/logs/vit_improved_v1_metrics.json
mkdir -p experiments/figures
mv experiments/logs/*.png experiments/figures/

# 2. 启动消融实验（后台运行）
nohup ./run_ablation_studies.sh > ablation_all.log 2>&1 &

# 3. 开始编写报告（使用模板）
# 打开 REPORT_TEMPLATE_CN.md 开始填写
```

### 同时进行（团队协作）:

- **成员1-3**: 编写报告第3-5节
- **成员4**: 准备图表，监控实验
- **成员5**: 整理文档，准备提交结构

---

**准备好开始了吗？立即执行第一步命令！** 🚀

