"""
Generate figures for experiment report (English version).
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

# Set font for better compatibility
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# Create output directory
output_dir = 'experiments/figures/report_figures'
os.makedirs(output_dir, exist_ok=True)

# Load all experiment data
experiments = {
    'vit_improved_v1': 'Full Improved Model',
    'ablation_baseline': 'Baseline Model',
    'ablation_autoaug': 'Baseline + AutoAugment',
    'ablation_large_model': 'Baseline + Large Model',
    'ablation_no_cnn_stem': 'Without CNN Stem',
    'ablation_cnn_baseline': 'CNN Baseline (ResNet)'
}

metrics_data = {}
for exp_name, display_name in experiments.items():
    metrics_path = f'experiments/logs/{exp_name}_metrics.json'
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics_data[exp_name] = json.load(f)
        print(f"Loaded {exp_name}")

# ============================================================
# Figure 1: Training curves for full improved model
# ============================================================
if 'vit_improved_v1' in metrics_data:
    data = metrics_data['vit_improved_v1']
    epochs = range(1, len(data['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Loss curve
    axes[0].plot(epochs, data['train_loss'], 'b-', label='Train Loss', alpha=0.8, linewidth=2)
    axes[0].plot(epochs, data['val_loss'], 'r-', label='Val Loss', alpha=0.8, linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Top-1 Accuracy
    axes[1].plot(epochs, data['train_top1'], 'b-', label='Train Top-1', alpha=0.8, linewidth=2)
    axes[1].plot(epochs, data['val_top1'], 'r-', label='Val Top-1', alpha=0.8, linewidth=2)
    best_idx = np.argmax(data['val_top1'])
    axes[1].axhline(y=data['val_top1'][best_idx], color='g', linestyle='--', alpha=0.5, linewidth=2)
    axes[1].scatter([best_idx+1], [data['val_top1'][best_idx]], color='g', s=100, zorder=5, 
                   label=f'Best: {data["val_top1"][best_idx]:.2f}%')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Top-1 Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    # Top-5 Accuracy
    axes[2].plot(epochs, data['train_top5'], 'b-', label='Train Top-5', alpha=0.8, linewidth=2)
    axes[2].plot(epochs, data['val_top5'], 'r-', label='Val Top-5', alpha=0.8, linewidth=2)
    best_idx5 = np.argmax(data['val_top5'])
    axes[2].axhline(y=data['val_top5'][best_idx5], color='g', linestyle='--', alpha=0.5, linewidth=2)
    axes[2].scatter([best_idx5+1], [data['val_top5'][best_idx5]], color='g', s=100, zorder=5, 
                   label=f'Best: {data["val_top5"][best_idx5]:.2f}%')
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Accuracy (%)', fontsize=12)
    axes[2].set_title('Top-5 Accuracy', fontsize=14, fontweight='bold')
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_curves.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{output_dir}/training_curves.pdf', bbox_inches='tight')
    print(f"Saved training curves to {output_dir}/training_curves.png")
    plt.close()

# ============================================================
# Figure 2: Ablation study comparison (Validation Top-1)
# ============================================================
fig, ax = plt.subplots(figsize=(12, 5))

colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12', '#1abc9c']
for i, (exp_name, display_name) in enumerate(experiments.items()):
    if exp_name in metrics_data:
        data = metrics_data[exp_name]
        epochs = range(1, len(data['val_top1']) + 1)
        ax.plot(epochs, data['val_top1'], label=display_name, color=colors[i % len(colors)], 
               alpha=0.8, linewidth=2)

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Validation Top-1 Accuracy (%)', fontsize=12)
ax.set_title('Ablation Study: Validation Accuracy Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(1, 100)

plt.tight_layout()
plt.savefig(f'{output_dir}/ablation_comparison.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{output_dir}/ablation_comparison.pdf', bbox_inches='tight')
print(f"Saved ablation comparison to {output_dir}/ablation_comparison.png")
plt.close()

# ============================================================
# Figure 3: Final results bar chart
# ============================================================
results = {
    'Full Improved': 70.49,
    'Baseline': 67.41,
    '+AutoAugment': 70.30,
    '+Large Model': 68.72,
    'w/o CNN Stem': 65.27,
    'CNN Baseline': 79.47
}

fig, ax = plt.subplots(figsize=(10, 6))

names = list(results.keys())
values = list(results.values())
colors = ['#2ecc71', '#95a5a6', '#3498db', '#9b59b6', '#e74c3c', '#f39c12']

bars = ax.bar(names, values, color=colors, edgecolor='black', linewidth=1.2)

# Add value labels
for bar, val in zip(bars, values):
    height = bar.get_height()
    ax.annotate(f'{val:.2f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Top-1 Accuracy (%)', fontsize=12)
ax.set_title('Experimental Results Summary', fontsize=14, fontweight='bold')
ax.set_ylim(60, 85)
ax.axhline(y=70.49, color='green', linestyle='--', alpha=0.5, linewidth=2, label='Our Best ViT')
ax.legend(fontsize=10)

plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(f'{output_dir}/results_bar_chart.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{output_dir}/results_bar_chart.pdf', bbox_inches='tight')
print(f"Saved bar chart to {output_dir}/results_bar_chart.png")
plt.close()

# ============================================================
# Figure 4: Component contribution analysis
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))

components = ['Baseline Model', '+AutoAugment', '+Large Model', 'Full Improved']
improvements = [67.41, 70.30, 68.72, 70.49]
baseline = 67.41

# Create horizontal bar chart
colors = ['#95a5a6', '#3498db', '#9b59b6', '#2ecc71']
bars = ax.barh(components, improvements, color=colors, edgecolor='black', linewidth=1.2)

# Add baseline reference line
ax.axvline(x=baseline, color='red', linestyle='--', linewidth=2, label=f'Baseline: {baseline}%')

# Add value labels
for bar, val in zip(bars, improvements):
    width = bar.get_width()
    ax.annotate(f'{val:.2f}%',
                xy=(width, bar.get_y() + bar.get_height()/2),
                xytext=(5, 0),
                textcoords="offset points",
                ha='left', va='center', fontsize=11, fontweight='bold')

ax.set_xlabel('Top-1 Accuracy (%)', fontsize=12)
ax.set_title('Component Contribution Analysis', fontsize=14, fontweight='bold')
ax.set_xlim(64, 75)
ax.legend(loc='lower right', fontsize=10)

plt.tight_layout()
plt.savefig(f'{output_dir}/component_analysis.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{output_dir}/component_analysis.pdf', bbox_inches='tight')
print(f"Saved component analysis to {output_dir}/component_analysis.png")
plt.close()

# ============================================================
# Figure 5: CNN Stem vs Pure Patch Embedding
# ============================================================
if 'vit_improved_v1' in metrics_data and 'ablation_no_cnn_stem' in metrics_data:
    fig, ax = plt.subplots(figsize=(10, 5))
    
    data_cnn = metrics_data['vit_improved_v1']
    data_no_cnn = metrics_data['ablation_no_cnn_stem']
    
    epochs_cnn = range(1, len(data_cnn['val_top1']) + 1)
    epochs_no_cnn = range(1, len(data_no_cnn['val_top1']) + 1)
    
    ax.plot(epochs_cnn, data_cnn['val_top1'], 'g-', label='With CNN Stem (70.49%)', linewidth=2)
    ax.plot(epochs_no_cnn, data_no_cnn['val_top1'], 'r-', label='Without CNN Stem (65.27%)', linewidth=2)
    
    ax.fill_between(epochs_cnn, data_cnn['val_top1'], data_no_cnn['val_top1'][:len(epochs_cnn)], 
                    alpha=0.2, color='green', label='Improvement from CNN Stem')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Top-1 Accuracy (%)', fontsize=12)
    ax.set_title('Impact of CNN Stem on ViT Performance', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cnn_stem_comparison.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{output_dir}/cnn_stem_comparison.pdf', bbox_inches='tight')
    print(f"Saved CNN stem comparison to {output_dir}/cnn_stem_comparison.png")
    plt.close()

# ============================================================
# Figure 6: ViT vs CNN comparison
# ============================================================
if 'vit_improved_v1' in metrics_data and 'ablation_cnn_baseline' in metrics_data:
    fig, ax = plt.subplots(figsize=(10, 5))
    
    data_vit = metrics_data['vit_improved_v1']
    data_cnn = metrics_data['ablation_cnn_baseline']
    
    epochs_vit = range(1, len(data_vit['val_top1']) + 1)
    epochs_cnn = range(1, len(data_cnn['val_top1']) + 1)
    
    ax.plot(epochs_vit, data_vit['val_top1'], 'b-', label='ViT (Ours, 70.49%)', linewidth=2)
    ax.plot(epochs_cnn, data_cnn['val_top1'], 'orange', label='CNN Baseline (79.47%)', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Top-1 Accuracy (%)', fontsize=12)
    ax.set_title('ViT vs CNN Baseline on CIFAR-100', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/vit_vs_cnn.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{output_dir}/vit_vs_cnn.pdf', bbox_inches='tight')
    print(f"Saved ViT vs CNN comparison to {output_dir}/vit_vs_cnn.png")
    plt.close()

print(f"\n✅ All figures saved to {output_dir}/")
print("\nGenerated figures:")
print("  1. training_curves.png - Training curves for full model")
print("  2. ablation_comparison.png - Ablation study comparison")
print("  3. results_bar_chart.png - Results summary bar chart")
print("  4. component_analysis.png - Component contribution analysis")
print("  5. cnn_stem_comparison.png - CNN Stem comparison")
print("  6. vit_vs_cnn.png - ViT vs CNN comparison")
