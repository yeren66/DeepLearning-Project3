#!/usr/bin/env python3
"""
完整检查所有实验结果
"""
import json
import os
from datetime import datetime

def check_all_results():
    print("="*100)
    print("实验完成度检查报告")
    print("="*100)
    print(f"检查时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. 检查实验metrics文件
    print("【1】实验数据文件检查")
    print("-" * 100)
    
    experiments = {
        'vit_improved_v1': '完整改进模型',
        'ablation_baseline': '基线模型 (小+无AutoAug)',
        'ablation_autoaug': '基线 + AutoAugment',
        'ablation_large_model': '基线 + 大模型',
        'ablation_no_cnn_stem': '完整 - CNN Stem',
        'ablation_cnn_baseline': 'CNN基线'
    }
    
    metrics_count = 0
    results = {}
    
    for exp_name, display_name in experiments.items():
        metrics_file = f'experiments/logs/{exp_name}_metrics.json'
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
            
            top1 = max(metrics['val_top1'])
            top5 = max(metrics['val_top5']) if 'val_top5' in metrics else 0
            best_epoch = metrics['val_top1'].index(top1)
            total_epochs = len(metrics['val_top1'])
            
            results[exp_name] = {
                'display_name': display_name,
                'top1': top1,
                'top5': top5,
                'best_epoch': best_epoch,
                'total_epochs': total_epochs
            }
            
            print(f"✓ {display_name:<35} | Top-1: {top1:>6.2f}% | Top-5: {top5:>6.2f}% | Epoch: {best_epoch:>3}/{total_epochs}")
            metrics_count += 1
        else:
            print(f"✗ {display_name:<35} | 未找到metrics文件")
    
    print(f"\n完成度: {metrics_count}/{len(experiments)} ({metrics_count*100//len(experiments)}%)\n")
    
    # 2. 检查checkpoints
    print("【2】模型检查点检查")
    print("-" * 100)
    
    best_pth = 'experiments/checkpoints/best.pth'
    if os.path.exists(best_pth):
        size = os.path.getsize(best_pth) / (1024*1024)  # MB
        print(f"✓ best.pth 存在 ({size:.1f} MB)")
    else:
        print("✗ best.pth 不存在")
    
    checkpoint_count = len([f for f in os.listdir('experiments/checkpoints') if f.endswith('.pth')])
    print(f"✓ 总检查点数量: {checkpoint_count}\n")
    
    # 3. 检查图表文件
    print("【3】图表文件检查")
    print("-" * 100)
    
    figures_dir = 'experiments/figures'
    if os.path.exists(figures_dir):
        png_files = [f for f in os.listdir(figures_dir) if f.endswith('.png')]
        print(f"✓ PNG图表数量: {len(png_files)}")
        for png in sorted(png_files):
            size = os.path.getsize(os.path.join(figures_dir, png)) / 1024  # KB
            print(f"  - {png:<50} ({size:>6.1f} KB)")
    else:
        print("✗ figures目录不存在")
    
    print()
    
    # 4. 检查分析结果文件
    print("【4】分析结果文件检查")
    print("-" * 100)
    
    analysis_files = [
        'experiments/figures/results_table.md',
        'experiments/figures/results_table.tex',
        'experiments/figures/all_results.json',
        'experiments/figures/results_summary.txt'
    ]
    
    for f in analysis_files:
        if os.path.exists(f):
            size = os.path.getsize(f)
            print(f"✓ {f:<60} ({size:>6} bytes)")
        else:
            print(f"✗ {f:<60} (不存在)")
    
    print()
    
    # 5. 生成结果汇总表
    print("="*100)
    print("实验结果汇总表")
    print("="*100)
    print(f"{'实验名称':<35} | {'Top-1':<8} | {'Top-5':<8} | {'最佳Epoch':<10} | {'相对基线提升':<12}")
    print("-" * 100)
    
    baseline_top1 = None
    for exp_name, display_name in experiments.items():
        if exp_name in results:
            r = results[exp_name]
            
            if '基线模型' in display_name:
                baseline_top1 = r['top1']
                improvement = "- (基线)"
            elif baseline_top1:
                improvement = f"+{r['top1']-baseline_top1:.2f}%"
            else:
                improvement = "-"
            
            print(f"{display_name:<35} | {r['top1']:>6.2f}% | {r['top5']:>6.2f}% | {r['best_epoch']:>10} | {improvement:<12}")
    
    print("="*100)
    
    # 6. 关键发现
    print("\n【关键发现】")
    print("-" * 100)
    
    if 'vit_improved_v1' in results and 'ablation_baseline' in results:
        main = results['vit_improved_v1']
        baseline = results['ablation_baseline']
        improvement = main['top1'] - baseline['top1']
        print(f"✓ 完整改进模型相比基线提升: +{improvement:.2f}%")
    
    if 'ablation_autoaug' in results and 'ablation_baseline' in results:
        autoaug = results['ablation_autoaug']
        baseline = results['ablation_baseline']
        improvement = autoaug['top1'] - baseline['top1']
        print(f"✓ AutoAugment贡献: +{improvement:.2f}%")
    
    if 'ablation_no_cnn_stem' in results and 'vit_improved_v1' in results:
        no_stem = results['ablation_no_cnn_stem']
        full = results['vit_improved_v1']
        loss = full['top1'] - no_stem['top1']
        print(f"✓ CNN Stem的重要性: +{loss:.2f}% (移除后损失)")
    
    if 'ablation_cnn_baseline' in results:
        cnn = results['ablation_cnn_baseline']
        print(f"✓ CNN基线性能: {cnn['top1']:.2f}% (作为参考)")
    
    print()
    
    # 7. 完整性评估
    print("="*100)
    print("完整性评估")
    print("="*100)
    
    all_complete = (
        metrics_count == len(experiments) and
        os.path.exists(best_pth) and
        len(png_files) >= 6
    )
    
    if all_complete:
        print("✅ 所有实验结果已完整获得！")
        print("\n✓ 6个实验的metrics文件")
        print("✓ 最佳模型checkpoint (best.pth)")
        print("✓ 6+张图表")
        print("✓ 分析结果文件")
        print("\n🎉 可以开始编写报告和打包提交了！")
    else:
        print("⚠️  部分结果缺失，请检查：")
        if metrics_count < len(experiments):
            print(f"  - 缺少 {len(experiments) - metrics_count} 个实验的metrics文件")
        if not os.path.exists(best_pth):
            print("  - 缺少 best.pth")
        if len(png_files) < 6:
            print(f"  - 图表数量不足 (当前: {len(png_files)}, 期望: 6+)")
    
    print("="*100)

if __name__ == '__main__':
    check_all_results()

