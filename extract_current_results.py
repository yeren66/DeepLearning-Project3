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
