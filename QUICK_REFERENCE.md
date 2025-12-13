# 快速参考卡片 📋

## 🚀 立即开始的命令

### 方案A: 完全自动化（推荐）⭐⭐⭐⭐⭐

```bash
cd /root/sy/DeepLearning-Project3
./run_complete_experiment.sh
```

**特点**:
- ✅ 一条命令完成所有实验
- ✅ 自动按顺序执行6个阶段
- ✅ 保存所有日志
- ⏱️ 需要10-12小时（可无人值守）

---

### 方案B: 分步执行（灵活控制）

#### 第1步: 训练主模型
```bash
cd /root/sy/DeepLearning-Project3
conda activate PyTorch-2.3.1

# 后台运行
nohup python train.py --exp-name vit_improved_main --epochs 200 \
  --batch-size 256 --lr 2e-3 > training_main.log 2>&1 &

# 监控进度
tail -f training_main.log
```

#### 第2步: 生成可视化
```bash
python visualization.py experiments/logs/vit_improved_main_metrics.json
python evaluate.py --checkpoint experiments/checkpoints/best.pth
mkdir -p experiments/figures
mv experiments/logs/*.png experiments/figures/
```

#### 第3步: 运行消融实验
```bash
# 自动化脚本
./run_ablation_studies.sh
```

#### 第4步: 分析结果
```bash
python analyze_ablation_results.py
```

#### 第5步: 编写报告
```bash
cp REPORT_TEMPLATE_CN.md my_report.md
# 使用编辑器填写
```

#### 第6步: 打包提交
```bash
cp report.pdf submission/
./prepare_submission.sh
```

---

## 📊 关键检查命令

### 查看GPU状态
```bash
nvidia-smi
watch -n 5 nvidia-smi  # 实时监控
```

### 检查训练进度
```bash
tail -f training_main.log
tail -50 training_main.log | grep "Epoch.*Top-1"
```

### 查看实验完成度
```bash
ls experiments/logs/*_metrics.json | wc -l
# 应该有6个: 1主模型 + 5消融实验
```

### 检查生成的图表
```bash
ls -lh experiments/figures/*.png
```

### 查看实验结果
```bash
cat experiments/figures/results_summary.txt
```

---

## 🗂️ 重要文件位置

### 配置文件
- `configs/config_vit_cifar100.py` - 主配置文件

### 实验结果
- `experiments/checkpoints/best.pth` - 最佳模型
- `experiments/logs/*_metrics.json` - 训练指标
- `experiments/figures/*.png` - 所有图表

### 文档
- `START_FROM_SCRATCH.md` - 详细执行指南（50页）
- `EXECUTION_TASKS.md` - 任务清单（45页）
- `REPORT_TEMPLATE_CN.md` - 报告模板（12页）
- `SUBMISSION_GUIDE_CN.md` - 提交指南

### 脚本
- `run_complete_experiment.sh` - 完整实验自动化 ⭐
- `run_ablation_studies.sh` - 消融实验
- `analyze_ablation_results.py` - 结果分析
- `prepare_submission.sh` - 打包提交

---

## ⏱️ 时间估算

| 阶段 | 时间 | 说明 |
|------|------|------|
| 主模型训练 (200轮) | 3-3.5小时 | 可后台运行 |
| 主模型训练 (70轮) | 1-1.5小时 | 快速版本 |
| 消融实验 (5×100轮) | 6-8小时 | 可后台运行 |
| 结果分析 | 1小时 | 自动化 |
| 报告撰写 | 3-4小时 | 使用模板 |
| 打包提交 | 1小时 | 自动化 |
| **总计** | **10-15小时** | 分2-3天 |

---

## 🎯 预期成果

### 实验数据
- ✅ 主模型 Top-1: 67-68%
- ✅ 5组消融对比数据
- ✅ 15+张高质量图表

### 报告内容
- ✅ 12页完整报告
- ✅ 详细消融分析
- ✅ 团队分工清晰

### 预期成绩
- 保守: 85-88分
- 预期: 88-92分
- 优秀: 92-95分

---

## 🚨 常见问题速查

### GPU内存不足
```bash
# 减小batch size
python train.py --batch-size 192  # 或 128
```

### 训练中断恢复
```bash
# 从检查点继续
python train.py --resume experiments/checkpoints/checkpoint_epoch_XX.pth
```

### 时间不够
**方案1**: 减少epoch到50-70
```bash
python train.py --epochs 50
```

**方案2**: 只做3个关键消融
- 基线
- 完整模型
- CNN对比

### 查看某个进程
```bash
ps aux | grep train.py
kill -9 <PID>  # 如需终止
```

---

## ✅ 提交前检查清单

- [ ] 主模型训练完成，有best.pth
- [ ] 6个metrics.json文件存在
- [ ] 10+张图表已生成
- [ ] 报告已完成，无XX.X%占位符
- [ ] 报告中所有图片正常显示
- [ ] 团队分工已填写
- [ ] 已生成report.pdf
- [ ] 运行`./prepare_submission.sh`
- [ ] 压缩包<100MB
- [ ] 代码可以运行（测试过）

---

## 📞 需要帮助？

### 详细文档
1. **START_FROM_SCRATCH.md** - 从零开始的完整指南
2. **EXECUTION_TASKS.md** - 详细任务分解
3. **REPORT_TEMPLATE_CN.md** - 报告模板
4. **SUBMISSION_GUIDE_CN.md** - 提交指南

### 关键脚本
1. `./run_complete_experiment.sh` - 全自动
2. `python verify_improvements.py` - 验证配置
3. `python visualization.py <metrics.json>` - 生成图表
4. `python analyze_ablation_results.py` - 分析对比

---

## 💡 效率提示

### 1. 利用后台运行
```bash
nohup <命令> > log.txt 2>&1 &
```

### 2. 并行工作
- 训练时同时编写报告前几节
- 主模型训练完后立即开始消融实验

### 3. 使用提供的模板
- 报告模板80%可直接用
- 只需填入数据和插入图片

### 4. 团队分工
- 5人可同时写报告不同章节
- 1人监控实验，4人写报告

---

## 🎯 核心创新点（报告重点）

1. **混合CNN-Transformer架构**
   - CNN Stem提供归纳偏置
   - 贡献: +5-8%

2. **针对小数据集优化**
   - 4×4小patch size
   - 强数据增强
   - 贡献: +3-4%

3. **系统的消融实验**
   - 验证每个组件贡献
   - 定量分析

**在报告中强调这些点！**

---

**祝实验顺利！** 🚀

需要帮助随时查看详细文档。

