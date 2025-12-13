#!/bin/bash
# 完整实验一键执行脚本
# 从头开始完成所有实验

set -e  # 遇到错误立即退出

echo "======================================================================"
echo "Vision Transformer CIFAR-100 完整实验执行"
echo "======================================================================"
echo ""
echo "这个脚本将自动完成："
echo "  1. 训练主模型（200轮）"
echo "  2. 生成主模型可视化"
echo "  3. 运行5组消融实验"
echo "  4. 分析结果并生成图表"
echo ""
echo "预计总时间: 10-12小时"
echo ""
read -p "确认开始？(y/n) " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

# 激活环境
eval "$(conda shell.bash hook)"
conda activate PyTorch-2.3.1

cd /root/sy/DeepLearning-Project3

# 创建日志目录
mkdir -p logs_execution

echo ""
echo "======================================================================"
echo "阶段0: 环境验证"
echo "======================================================================"
python verify_improvements.py || exit 1

echo ""
echo "======================================================================"
echo "阶段1: 训练主模型（完整改进版，200轮）"
echo "======================================================================"
echo "开始时间: $(date)"

# 确保使用改进配置
if [ ! -f configs/config_vit_cifar100_main.py ]; then
    cp configs/config_vit_cifar100.py configs/config_vit_cifar100_main.py
fi

# 训练主模型
python train.py \
  --exp-name vit_improved_main \
  --epochs 200 \
  --batch-size 256 \
  --lr 2e-3 \
  2>&1 | tee logs_execution/01_main_training.log

echo "✓ 主模型训练完成"
echo "完成时间: $(date)"

# 检查是否生成best.pth
if [ ! -f experiments/checkpoints/best.pth ]; then
    echo "错误: best.pth未生成！"
    exit 1
fi

echo ""
echo "======================================================================"
echo "阶段2: 生成主模型可视化"
echo "======================================================================"

# 创建figures目录
mkdir -p experiments/figures

# 生成训练曲线
python visualization.py experiments/logs/vit_improved_main_metrics.json

# 评估模型
python evaluate.py --checkpoint experiments/checkpoints/best.pth

# 整理图片
mv experiments/logs/*.png experiments/figures/ 2>/dev/null || true

echo "✓ 主模型可视化完成"
ls -lh experiments/figures/vit_improved_main*.png

echo ""
echo "======================================================================"
echo "阶段3: 运行消融实验（5组，每组100轮）"
echo "======================================================================"
echo "开始时间: $(date)"
echo ""

# ============================================================================
# 实验A: 基线模型
# ============================================================================
echo "--- 消融实验 1/5: 基线模型 (小+无AutoAug) ---"

# 修改配置为基线
sed -i.bak \
  -e 's/embed_dim: int = 224/embed_dim: int = 192/' \
  -e 's/depth: int = 10/depth: int = 9/' \
  -e 's/num_heads: int = 4/num_heads: int = 3/' \
  -e 's/use_autoaugment: bool = True/use_autoaugment: bool = False/' \
  -e 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' \
  -e 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' \
  -e 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' \
  -e 's/learning_rate: float = 2e-3/learning_rate: float = 1.5e-3/' \
  configs/config_vit_cifar100.py

python train.py --exp-name ablation_baseline --epochs 100 \
  2>&1 | tee logs_execution/02_ablation_baseline.log

# 恢复配置
cp configs/config_vit_cifar100_main.py configs/config_vit_cifar100.py

echo "✓ 实验 1/5 完成"

# ============================================================================
# 实验B: 基线 + AutoAugment
# ============================================================================
echo "--- 消融实验 2/5: 基线 + AutoAugment ---"

sed -i.bak \
  -e 's/embed_dim: int = 224/embed_dim: int = 192/' \
  -e 's/depth: int = 10/depth: int = 9/' \
  -e 's/num_heads: int = 4/num_heads: int = 3/' \
  -e 's/use_autoaugment: bool = True/use_autoaugment: bool = True/' \
  -e 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' \
  -e 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' \
  -e 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' \
  -e 's/learning_rate: float = 2e-3/learning_rate: float = 1.5e-3/' \
  configs/config_vit_cifar100.py

python train.py --exp-name ablation_autoaug --epochs 100 \
  2>&1 | tee logs_execution/03_ablation_autoaug.log

cp configs/config_vit_cifar100_main.py configs/config_vit_cifar100.py

echo "✓ 实验 2/5 完成"

# ============================================================================
# 实验C: 基线 + 大模型
# ============================================================================
echo "--- 消融实验 3/5: 基线 + 大模型 ---"

sed -i.bak \
  -e 's/use_autoaugment: bool = True/use_autoaugment: bool = False/' \
  -e 's/drop_rate: float = 0.1/drop_rate: float = 0.0/' \
  -e 's/attn_drop_rate: float = 0.1/attn_drop_rate: float = 0.0/' \
  -e 's/drop_path_rate: float = 0.2/drop_path_rate: float = 0.1/' \
  configs/config_vit_cifar100.py

python train.py --exp-name ablation_large_model --epochs 100 --lr 2e-3 \
  2>&1 | tee logs_execution/04_ablation_large_model.log

cp configs/config_vit_cifar100_main.py configs/config_vit_cifar100.py

echo "✓ 实验 3/5 完成"

# ============================================================================
# 实验D: 完整模型 - CNN Stem
# ============================================================================
echo "--- 消融实验 4/5: 完整模型但无CNN Stem ---"

sed -i.bak 's/use_cnn_stem: bool = True/use_cnn_stem: bool = False/' \
  configs/config_vit_cifar100.py

python train.py --exp-name ablation_no_cnn_stem --epochs 100 --lr 2e-3 \
  2>&1 | tee logs_execution/05_ablation_no_cnn_stem.log

sed -i 's/use_cnn_stem: bool = False/use_cnn_stem: bool = True/' \
  configs/config_vit_cifar100.py

echo "✓ 实验 4/5 完成"

# ============================================================================
# 实验E: CNN基线
# ============================================================================
echo "--- 消融实验 5/5: CNN基线 ---"

sed -i.bak "s/model_type: Literal\['vit', 'cnn_baseline'\] = 'vit'/model_type: Literal['vit', 'cnn_baseline'] = 'cnn_baseline'/" \
  configs/config_vit_cifar100.py

python train.py --exp-name ablation_cnn_baseline --epochs 100 --lr 2e-3 \
  2>&1 | tee logs_execution/06_ablation_cnn_baseline.log

sed -i "s/model_type: Literal\['vit', 'cnn_baseline'\] = 'cnn_baseline'/model_type: Literal['vit', 'cnn_baseline'] = 'vit'/" \
  configs/config_vit_cifar100.py

echo "✓ 实验 5/5 完成"

# 恢复主配置
cp configs/config_vit_cifar100_main.py configs/config_vit_cifar100.py

echo ""
echo "✓ 所有消融实验完成"
echo "完成时间: $(date)"

echo ""
echo "======================================================================"
echo "阶段4: 分析结果并生成图表"
echo "======================================================================"

# 为每个消融实验生成可视化
for exp in ablation_baseline ablation_autoaug ablation_large_model ablation_no_cnn_stem ablation_cnn_baseline; do
    if [ -f "experiments/logs/${exp}_metrics.json" ]; then
        echo "生成 ${exp} 的训练曲线..."
        python visualization.py experiments/logs/${exp}_metrics.json
    fi
done

# 整理图片
mv experiments/logs/*.png experiments/figures/ 2>/dev/null || true

# 运行自动分析
echo "运行对比分析..."
python analyze_ablation_results.py 2>&1 | tee logs_execution/07_analysis.log

echo ""
echo "✓ 结果分析完成"

echo ""
echo "======================================================================"
echo "阶段5: 提取所有结果数据"
echo "======================================================================"

# 创建结果提取脚本
cat > extract_all_results.py << 'EOF'
#!/usr/bin/env python3
import json
import os
from datetime import datetime

experiments = {
    'vit_improved_main': '完整改进模型',
    'ablation_baseline': '基线模型 (小+无AutoAug)',
    'ablation_autoaug': '基线 + AutoAugment',
    'ablation_large_model': '基线 + 大模型',
    'ablation_no_cnn_stem': '完整 - CNN Stem',
    'ablation_cnn_baseline': 'CNN基线'
}

print("="*95)
print("所有实验结果汇总 - {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
print("="*95)
print(f"{'实验名称':<32} | {'最佳Top-1':<12} | {'最佳Top-5':<12} | {'最佳Epoch':<10} | {'提升':<12}")
print("-"*95)

baseline_top1 = None
results = {}

for exp_name, display_name in experiments.items():
    metrics_file = f'experiments/logs/{exp_name}_metrics.json'
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        
        top1 = max(metrics['val_top1'])
        top5 = max(metrics['val_top5']) if 'val_top5' in metrics else 0
        best_epoch = metrics['val_top1'].index(top1)
        
        # 保存结果
        results[exp_name] = {
            'display_name': display_name,
            'top1': top1,
            'top5': top5,
            'best_epoch': best_epoch
        }
        
        # 计算相对基线的提升
        if '基线模型' in display_name:
            baseline_top1 = top1
            improvement = "-"
        elif baseline_top1:
            improvement = f"+{top1-baseline_top1:.2f}%"
        else:
            improvement = "-"
        
        print(f"{display_name:<32} | {top1:>10.2f}% | {top5:>10.2f}% | {best_epoch:>10} | {improvement:<12}")
    else:
        print(f"{display_name:<32} | {'未完成':<10}")

print("="*95)

# 保存为JSON
with open('experiments/figures/all_results.json', 'w') as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("\n结果已保存到: experiments/figures/all_results.json")

# 生成Markdown表格
with open('experiments/figures/results_summary.md', 'w') as f:
    f.write("# 实验结果汇总\n\n")
    f.write("| 实验名称 | 最佳Top-1 | 最佳Top-5 | 最佳Epoch | 提升 |\n")
    f.write("|---------|-----------|-----------|-----------|------|\n")
    
    baseline_top1 = None
    for exp_name, display_name in experiments.items():
        if exp_name in results:
            r = results[exp_name]
            if '基线模型' in display_name:
                baseline_top1 = r['top1']
                improvement = "-"
            elif baseline_top1:
                improvement = f"+{r['top1']-baseline_top1:.2f}%"
            else:
                improvement = "-"
            
            f.write(f"| {display_name} | {r['top1']:.2f}% | {r['top5']:.2f}% | {r['best_epoch']} | {improvement} |\n")

print("Markdown表格已保存到: experiments/figures/results_summary.md")
EOF

python extract_all_results.py | tee experiments/figures/results_summary.txt

echo ""
echo "======================================================================"
echo "完成！所有实验已执行完毕"
echo "======================================================================"
echo ""
echo "生成的文件："
echo ""
echo "📊 实验数据："
echo "  - experiments/logs/*_metrics.json (6个实验的指标文件)"
echo "  - experiments/checkpoints/best.pth (最佳模型)"
echo ""
echo "📈 图表："
echo "  - experiments/figures/*.png (15+张图表)"
echo "  - experiments/figures/ablation_comparison.png (对比图)"
echo "  - experiments/figures/component_contribution.png (贡献图)"
echo ""
echo "📝 分析结果："
echo "  - experiments/figures/results_summary.txt (结果汇总)"
echo "  - experiments/figures/results_summary.md (Markdown表格)"
echo "  - experiments/figures/all_results.json (JSON数据)"
echo ""
echo "📋 日志："
echo "  - logs_execution/*.log (所有训练日志)"
echo ""
echo "接下来："
echo "  1. 查看结果: cat experiments/figures/results_summary.txt"
echo "  2. 编写报告: 使用 REPORT_TEMPLATE_CN.md 作为模板"
echo "  3. 打包提交: ./prepare_submission.sh"
echo ""
echo "完成时间: $(date)"
echo ""
echo "🎉 祝贺完成所有实验！"

