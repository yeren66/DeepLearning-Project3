#!/usr/bin/env python3
"""
消融实验结果分析和可视化
生成用于报告的图表和表格
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 设置绘图风格
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
# plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

# 实验配置
EXPERIMENTS = {
    'vit_improved_v1': {
        'name': '完整改进模型',
        'color': 'red',
        'marker': 'o',
        'description': 'Depth=10, Dim=224, AutoAug, Dropout'
    },
    'ablation_baseline': {
        'name': '基线模型',
        'color': 'gray',
        'marker': 's',
        'description': 'Depth=9, Dim=192, 无AutoAug'
    },
    'ablation_autoaug': {
        'name': '+AutoAugment',
        'color': 'blue',
        'marker': '^',
        'description': '基线 + AutoAugment'
    },
    'ablation_large_model': {
        'name': '+大模型',
        'color': 'green',
        'marker': 'v',
        'description': '基线 + Depth=10, Dim=224'
    },
    'ablation_no_cnn_stem': {
        'name': '无CNN Stem',
        'color': 'orange',
        'marker': 'D',
        'description': '完整模型但无CNN Stem'
    },
    'ablation_cnn_baseline': {
        'name': 'CNN基线',
        'color': 'purple',
        'marker': 'p',
        'description': 'ResNet风格CNN'
    }
}

def load_metrics(exp_name):
    """加载实验指标"""
    metrics_file = f'experiments/logs/{exp_name}_metrics.json'
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            return json.load(f)
    return None

def get_final_accuracy(metrics):
    """获取最终准确率"""
    if metrics and 'val_top1' in metrics:
        return max(metrics['val_top1'])
    return None

def plot_training_curves_comparison():
    """绘制训练曲线对比"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 加载所有实验数据
    exp_data = {}
    for exp_name, config in EXPERIMENTS.items():
        metrics = load_metrics(exp_name)
        if metrics:
            exp_data[exp_name] = metrics
    
    # 绘制Top-1准确率
    ax = axes[0, 0]
    for exp_name, metrics in exp_data.items():
        config = EXPERIMENTS[exp_name]
        epochs = list(range(len(metrics['val_top1'])))
        ax.plot(epochs, metrics['val_top1'], 
               label=config['name'],
               color=config['color'],
               marker=config['marker'],
               markersize=3,
               markevery=max(1, len(epochs)//10),
               linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Top-1 Accuracy (%)', fontsize=12)
    ax.set_title('验证集Top-1准确率对比', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 绘制Top-5准确率
    ax = axes[0, 1]
    for exp_name, metrics in exp_data.items():
        config = EXPERIMENTS[exp_name]
        if 'val_top5' in metrics:
            epochs = list(range(len(metrics['val_top5'])))
            ax.plot(epochs, metrics['val_top5'],
                   label=config['name'],
                   color=config['color'],
                   marker=config['marker'],
                   markersize=3,
                   markevery=max(1, len(epochs)//10),
                   linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Top-5 Accuracy (%)', fontsize=12)
    ax.set_title('验证集Top-5准确率对比', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 绘制Loss曲线
    ax = axes[1, 0]
    for exp_name, metrics in exp_data.items():
        config = EXPERIMENTS[exp_name]
        epochs = list(range(len(metrics['val_loss'])))
        ax.plot(epochs, metrics['val_loss'],
               label=config['name'],
               color=config['color'],
               marker=config['marker'],
               markersize=3,
               markevery=max(1, len(epochs)//10),
               linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('验证集Loss对比', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 绘制最终结果柱状图
    ax = axes[1, 1]
    exp_names = []
    top1_scores = []
    top5_scores = []
    colors = []
    
    for exp_name, metrics in exp_data.items():
        config = EXPERIMENTS[exp_name]
        exp_names.append(config['name'])
        top1_scores.append(max(metrics['val_top1']))
        if 'val_top5' in metrics:
            top5_scores.append(max(metrics['val_top5']))
        else:
            top5_scores.append(0)
        colors.append(config['color'])
    
    x = np.arange(len(exp_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, top1_scores, width, label='Top-1', color=colors, alpha=0.8)
    bars2 = ax.bar(x + width/2, top5_scores, width, label='Top-5', color=colors, alpha=0.5)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('最终准确率对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('experiments/figures/ablation_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✅ 保存: experiments/figures/ablation_comparison.png")
    plt.close()

def generate_results_table():
    """生成结果对比表格"""
    print("\n" + "="*80)
    print("消融实验结果汇总表")
    print("="*80)
    
    # 表头
    header = f"{'实验名称':<20} | {'最佳Top-1':<12} | {'最佳Top-5':<12} | {'说明':<30}"
    print(header)
    print("-"*80)
    
    # 数据行
    results = []
    for exp_name, config in EXPERIMENTS.items():
        metrics = load_metrics(exp_name)
        if metrics:
            top1 = max(metrics['val_top1'])
            top5 = max(metrics['val_top5']) if 'val_top5' in metrics else 0
            results.append({
                'name': config['name'],
                'top1': top1,
                'top5': top5,
                'desc': config['description']
            })
            print(f"{config['name']:<20} | {top1:>10.2f}% | {top5:>10.2f}% | {config['description']:<30}")
    
    print("="*80)
    
    # 保存为LaTeX表格
    latex_table = """\\begin{table}[h]
\\centering
\\caption{消融实验结果对比}
\\label{tab:ablation}
\\begin{tabular}{lccl}
\\hline
\\textbf{实验配置} & \\textbf{Top-1 Acc.} & \\textbf{Top-5 Acc.} & \\textbf{说明} \\\\
\\hline
"""
    
    for result in results:
        latex_table += f"{result['name']} & {result['top1']:.2f}\\% & {result['top5']:.2f}\\% & {result['desc']} \\\\\n"
    
    latex_table += """\\hline
\\end{tabular}
\\end{table}
"""
    
    with open('experiments/figures/results_table.tex', 'w', encoding='utf-8') as f:
        f.write(latex_table)
    print(f"\n✅ LaTeX表格保存: experiments/figures/results_table.tex")
    
    # 保存为Markdown表格
    md_table = "| 实验配置 | Top-1 Acc. | Top-5 Acc. | 说明 |\n"
    md_table += "|---------|-----------|-----------|------|\n"
    for result in results:
        md_table += f"| {result['name']} | {result['top1']:.2f}% | {result['top5']:.2f}% | {result['desc']} |\n"
    
    with open('experiments/figures/results_table.md', 'w', encoding='utf-8') as f:
        f.write(md_table)
    print(f"✅ Markdown表格保存: experiments/figures/results_table.md")
    
    return results

def plot_component_contribution():
    """绘制各组件贡献分析"""
    # 定义基线和各改进
    baseline = load_metrics('ablation_baseline')
    if not baseline:
        print("⚠️  警告: 未找到基线实验结果")
        return
    
    baseline_acc = max(baseline['val_top1'])
    
    # 计算各组件贡献
    contributions = {
        '基线': 0,
    }
    
    experiments_contrib = [
        ('ablation_autoaug', 'AutoAugment'),
        ('ablation_large_model', '大模型'),
        ('vit_improved_v1', '完整改进'),
    ]
    
    for exp_name, label in experiments_contrib:
        metrics = load_metrics(exp_name)
        if metrics:
            acc = max(metrics['val_top1'])
            contributions[label] = acc - baseline_acc
    
    # 绘制贡献图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    labels = list(contributions.keys())
    values = list(contributions.values())
    colors = ['gray', 'blue', 'green', 'red']
    
    bars = ax.bar(labels, values, color=colors, alpha=0.7)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'+{height:.2f}%' if height > 0 else f'{height:.2f}%',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('准确率提升 (%)', fontsize=12)
    ax.set_title(f'各改进组件对准确率的贡献\n(基线: {baseline_acc:.2f}%)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    
    plt.tight_layout()
    plt.savefig('experiments/figures/component_contribution.png', dpi=300, bbox_inches='tight')
    print(f"✅ 保存: experiments/figures/component_contribution.png")
    plt.close()

def analyze_training_efficiency():
    """分析训练效率"""
    print("\n" + "="*80)
    print("训练效率分析")
    print("="*80)
    
    for exp_name, config in EXPERIMENTS.items():
        metrics = load_metrics(exp_name)
        if metrics:
            epochs = len(metrics['val_top1'])
            final_acc = max(metrics['val_top1'])
            epoch_to_60 = next((i for i, acc in enumerate(metrics['val_top1']) if acc >= 60), None)
            
            print(f"\n{config['name']}:")
            print(f"  训练轮数: {epochs}")
            print(f"  最终准确率: {final_acc:.2f}%")
            if epoch_to_60:
                print(f"  达到60%用时: {epoch_to_60} epochs")
            
            # 计算训练曲线平滑度 (方差)
            acc_variance = np.var(np.diff(metrics['val_top1']))
            print(f"  训练稳定性: {acc_variance:.4f} (越小越稳定)")

def main():
    """主函数"""
    print("🔍 消融实验结果分析\n")
    
    # 创建输出目录
    os.makedirs('experiments/figures', exist_ok=True)
    
    # 1. 生成结果表格
    print("📊 生成结果对比表格...")
    results = generate_results_table()
    
    # 2. 绘制训练曲线对比
    print("\n📈 绘制训练曲线对比...")
    plot_training_curves_comparison()
    
    # 3. 绘制组件贡献分析
    print("\n🔬 分析各组件贡献...")
    plot_component_contribution()
    
    # 4. 分析训练效率
    analyze_training_efficiency()
    
    # 5. 生成总结报告
    print("\n" + "="*80)
    print("📝 分析完成！生成文件:")
    print("="*80)
    print("  - experiments/figures/ablation_comparison.png (训练曲线对比)")
    print("  - experiments/figures/component_contribution.png (组件贡献)")
    print("  - experiments/figures/results_table.tex (LaTeX表格)")
    print("  - experiments/figures/results_table.md (Markdown表格)")
    print("\n这些文件可以直接用于实验报告！")

if __name__ == "__main__":
    main()

