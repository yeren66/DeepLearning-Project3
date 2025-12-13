#!/bin/bash
# 快速启动脚本 - 立即开始完成项目

echo "========================================"
echo "Vision Transformer 项目快速启动"
echo "========================================"
echo ""

# 激活环境
echo "✓ 激活PyTorch环境..."
eval "$(conda shell.bash hook)"
conda activate PyTorch-2.3.1

cd /root/sy/DeepLearning-Project3

echo ""
echo "========================================"
echo "第1步: 生成主模型可视化"
echo "========================================"

# 创建figures目录
mkdir -p experiments/figures

# 生成主模型训练曲线
echo "生成训练曲线..."
python visualization.py experiments/logs/vit_improved_v1_metrics.json

# 评估模型
echo "评估模型并生成混淆矩阵..."
python evaluate.py --checkpoint experiments/checkpoints/best.pth

# 移动图片到figures目录
echo "整理图片..."
mv experiments/logs/*.png experiments/figures/ 2>/dev/null || true

echo "✓ 主模型可视化完成！"
echo "  生成的图片在: experiments/figures/"
ls -lh experiments/figures/*.png | head -5

echo ""
echo "========================================"
echo "第2步: 启动消融实验（后台运行）"
echo "========================================"

echo "这将需要6-8小时完成所有5组消融实验"
echo ""
read -p "是否立即启动消融实验？(y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "启动消融实验..."
    nohup ./run_ablation_studies.sh > ablation_all.log 2>&1 &
    ABLATION_PID=$!
    echo $ABLATION_PID > ablation.pid
    echo "✓ 消融实验已在后台启动！"
    echo "  进程ID: $ABLATION_PID"
    echo "  日志文件: ablation_all.log"
    echo ""
    echo "监控命令:"
    echo "  tail -f ablation_all.log     # 查看实时日志"
    echo "  watch -n 5 nvidia-smi        # 监控GPU使用"
    echo "  ps aux | grep train.py       # 查看进程状态"
else
    echo "跳过消融实验"
    echo "你可以稍后运行: ./run_ablation_studies.sh"
fi

echo ""
echo "========================================"
echo "第3步: 提取当前结果"
echo "========================================"

# 创建快速结果提取脚本
cat > extract_current_results.py << 'PYTHON_EOF'
import json
import os

print("\n" + "="*80)
print("当前实验结果汇总")
print("="*80)

# 主模型结果
main_result = "experiments/logs/vit_improved_v1_metrics.json"
if os.path.exists(main_result):
    with open(main_result, 'r') as f:
        metrics = json.load(f)
    top1 = max(metrics['val_top1'])
    top5 = max(metrics['val_top5']) if 'val_top5' in metrics else 0
    epoch = metrics['val_top1'].index(top1)
    
    print(f"\n主模型 (完整改进配置):")
    print(f"  ✓ Top-1 Accuracy: {top1:.2f}%")
    print(f"  ✓ Top-5 Accuracy: {top5:.2f}%")
    print(f"  ✓ 最佳Epoch: {epoch}")
    print(f"  ✓ 训练轮数: {len(metrics['val_top1'])}")

# 检查消融实验
print(f"\n消融实验进度:")
ablation_exps = [
    'ablation_baseline',
    'ablation_with_autoaug',
    'ablation_large_model',
    'ablation_no_cnn_stem',
    'ablation_cnn_baseline'
]

completed = 0
for exp in ablation_exps:
    metrics_file = f'experiments/logs/{exp}_metrics.json'
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        top1 = max(metrics['val_top1'])
        print(f"  ✓ {exp}: {top1:.2f}%")
        completed += 1
    else:
        print(f"  ⏳ {exp}: 待完成")

print(f"\n完成度: {completed}/5")
print("="*80)
PYTHON_EOF

python extract_current_results.py

echo ""
echo "========================================"
echo "接下来的步骤"
echo "========================================"

echo ""
echo "1. 📊 等待消融实验完成 (6-8小时)"
echo "   监控: tail -f ablation_all.log"
echo ""
echo "2. 📈 实验完成后，运行分析:"
echo "   python analyze_ablation_results.py"
echo ""
echo "3. 📝 编写实验报告:"
echo "   使用模板: REPORT_TEMPLATE_CN.md"
echo "   参考指南: EXECUTION_TASKS.md"
echo ""
echo "4. 📦 打包提交:"
echo "   ./prepare_submission.sh"
echo ""

# 创建提醒文件
cat > NEXT_STEPS.txt << 'EOF'
项目执行后续步骤
===============

当前状态: 
✓ 主模型训练完成 (67.57%)
✓ 主模型可视化已生成
⏳ 消融实验进行中...

等待消融实验完成后：

1. 运行分析脚本
   python analyze_ablation_results.py

2. 查看生成的图表
   ls experiments/figures/

3. 编写报告
   - 打开 REPORT_TEMPLATE_CN.md
   - 填入实验数据
   - 插入图片
   - 完成团队分工部分

4. 打包提交
   ./prepare_submission.sh

详细任务清单: EXECUTION_TASKS.md
提交指南: SUBMISSION_GUIDE_CN.md

快速查看实验进度:
tail -f ablation_all.log
python extract_current_results.py
EOF

echo "========================================"
echo "✓ 快速启动完成！"
echo "========================================"
echo ""
echo "后续步骤已保存到: NEXT_STEPS.txt"
echo "详细任务清单: EXECUTION_TASKS.md"
echo ""
echo "祝实验顺利！🚀"

