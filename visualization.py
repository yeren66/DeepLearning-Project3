"""
Visualization utilities for training curves and attention maps.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from typing import Dict, List, Optional
import seaborn as sns


def plot_training_curves(
    metrics_path: str,
    save_dir: str,
    exp_name: str = 'experiment'
):
    """
    Plot and save training curves from metrics JSON file.
    
    Args:
        metrics_path: Path to metrics JSON file
        save_dir: Directory to save plots
        exp_name: Experiment name for plot titles
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Load metrics
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    # Extract data
    epochs = list(range(len(metrics['train_loss'])))
    train_loss = [v for v in metrics['train_loss'] if v is not None]
    train_top1 = [v for v in metrics['train_top1'] if v is not None]
    train_top5 = [v for v in metrics['train_top5'] if v is not None]
    val_loss = [v for v in metrics.get('val_loss', []) if v is not None]
    val_top1 = [v for v in metrics.get('val_top1', []) if v is not None]
    val_top5 = [v for v in metrics.get('val_top5', []) if v is not None]
    
    # Adjust epochs to match data length
    train_epochs = list(range(len(train_loss)))
    val_epochs = list(range(len(val_loss)))
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # Plot 1: Loss curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_epochs, train_loss, label='Train Loss', linewidth=2)
    if val_loss:
        plt.plot(val_epochs, val_loss, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(f'{exp_name} - Loss Curves', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    loss_path = os.path.join(save_dir, f'{exp_name}_loss_curve.png')
    plt.savefig(loss_path, dpi=300, bbox_inches='tight')
    print(f"Saved loss curve to {loss_path}")
    plt.close()
    
    # Plot 2: Top-1 Accuracy curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_epochs, train_top1, label='Train Top-1', linewidth=2)
    if val_top1:
        plt.plot(val_epochs, val_top1, label='Validation Top-1', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Top-1 Accuracy (%)', fontsize=12)
    plt.title(f'{exp_name} - Top-1 Accuracy Curves', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    acc1_path = os.path.join(save_dir, f'{exp_name}_top1_accuracy_curve.png')
    plt.savefig(acc1_path, dpi=300, bbox_inches='tight')
    print(f"Saved Top-1 accuracy curve to {acc1_path}")
    plt.close()
    
    # Plot 3: Top-5 Accuracy curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_epochs, train_top5, label='Train Top-5', linewidth=2)
    if val_top5:
        plt.plot(val_epochs, val_top5, label='Validation Top-5', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Top-5 Accuracy (%)', fontsize=12)
    plt.title(f'{exp_name} - Top-5 Accuracy Curves', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    acc5_path = os.path.join(save_dir, f'{exp_name}_top5_accuracy_curve.png')
    plt.savefig(acc5_path, dpi=300, bbox_inches='tight')
    print(f"Saved Top-5 accuracy curve to {acc5_path}")
    plt.close()
    
    # Plot 4: Combined accuracy plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Top-1
    ax1.plot(train_epochs, train_top1, label='Train', linewidth=2)
    if val_top1:
        ax1.plot(val_epochs, val_top1, label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Top-1 Accuracy (%)', fontsize=12)
    ax1.set_title('Top-1 Accuracy', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Top-5
    ax2.plot(train_epochs, train_top5, label='Train', linewidth=2)
    if val_top5:
        ax2.plot(val_epochs, val_top5, label='Validation', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Top-5 Accuracy (%)', fontsize=12)
    ax2.set_title('Top-5 Accuracy', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(f'{exp_name} - Accuracy Curves', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    combined_path = os.path.join(save_dir, f'{exp_name}_combined_accuracy.png')
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    print(f"Saved combined accuracy curves to {combined_path}")
    plt.close()


def visualize_attention_maps(
    model,
    images: torch.Tensor,
    save_dir: str,
    layer_idx: int = -1,
    num_images: int = 4,
    denormalize: bool = True,
    mean: tuple = (0.5071, 0.4867, 0.4408),
    std: tuple = (0.2675, 0.2565, 0.2761)
):
    """
    Visualize attention maps from Vision Transformer.
    
    Args:
        model: Vision Transformer model
        images: Input images (B, C, H, W)
        save_dir: Directory to save visualizations
        layer_idx: Which transformer layer to visualize (-1 for last layer)
        num_images: Number of images to visualize
        denormalize: Whether to denormalize images for display
        mean: Mean for denormalization
        std: Std for denormalization
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    device = next(model.parameters()).device
    images = images.to(device)
    
    # This is a simplified version - full implementation would require
    # modifying the model to return attention weights
    print("Note: Full attention visualization requires model modification to return attention weights.")
    print("This is a placeholder for the visualization functionality.")
    
    # For demonstration, we'll create a simple visualization of input images
    num_images = min(num_images, images.size(0))
    
    fig, axes = plt.subplots(1, num_images, figsize=(4 * num_images, 4))
    if num_images == 1:
        axes = [axes]
    
    for i in range(num_images):
        img = images[i].cpu()
        
        # Denormalize
        if denormalize:
            for c in range(3):
                img[c] = img[c] * std[c] + mean[c]
        
        # Clip to [0, 1]
        img = torch.clamp(img, 0, 1)
        
        # Convert to numpy and transpose
        img_np = img.permute(1, 2, 0).numpy()
        
        axes[i].imshow(img_np)
        axes[i].axis('off')
        axes[i].set_title(f'Image {i+1}')
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'attention_visualization.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved attention visualization to {save_path}")
    plt.close()


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    save_path: str,
    class_names: Optional[List[str]] = None,
    normalize: bool = True,
    figsize: tuple = (12, 10)
):
    """
    Plot confusion matrix.
    
    Args:
        confusion_matrix: Confusion matrix (num_classes, num_classes)
        save_path: Path to save plot
        class_names: List of class names
        normalize: Whether to normalize the matrix
        figsize: Figure size
    """
    if normalize:
        confusion_matrix = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=figsize)
    
    # For CIFAR-100 with 100 classes, show a heatmap without labels
    if confusion_matrix.shape[0] == 100:
        sns.heatmap(
            confusion_matrix,
            cmap='Blues',
            square=True,
            cbar_kws={'label': 'Normalized Count' if normalize else 'Count'},
            vmin=0,
            vmax=1 if normalize else None
        )
        plt.xlabel('Predicted Class', fontsize=12)
        plt.ylabel('True Class', fontsize=12)
        plt.title('Confusion Matrix (100 Classes)', fontsize=14, fontweight='bold')
    else:
        # Smaller number of classes - can show labels
        sns.heatmap(
            confusion_matrix,
            annot=False,
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            square=True,
            xticklabels=class_names if class_names else 'auto',
            yticklabels=class_names if class_names else 'auto',
            cbar_kws={'label': 'Normalized Count' if normalize else 'Count'}
        )
        plt.xlabel('Predicted Class', fontsize=12)
        plt.ylabel('True Class', fontsize=12)
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved confusion matrix to {save_path}")
    plt.close()


if __name__ == '__main__':
    """Example usage for plotting training curves."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python visualization.py <metrics_json_path>")
        sys.exit(1)
    
    metrics_path = sys.argv[1]
    save_dir = os.path.dirname(metrics_path)
    exp_name = os.path.splitext(os.path.basename(metrics_path))[0]
    
    plot_training_curves(metrics_path, save_dir, exp_name)
