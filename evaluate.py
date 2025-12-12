"""
Evaluation script for trained models on CIFAR-100 test set.
"""

import os
import sys
import argparse
import json
import torch
import torch.nn as nn
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config_vit_cifar100 import config
from datasets import get_dataloaders
from models.vit_cifar import create_model
from metrics import topk_accuracy, ConfusionMatrix
from utils import set_seed, get_device, load_checkpoint


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate Vision Transformer on CIFAR-100')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size for evaluation')
    parser.add_argument('--output', type=str, default=None, help='Output path for results')
    parser.add_argument('--show-confusion', action='store_true', help='Show confusion matrix')
    return parser.parse_args()


def evaluate(model, test_loader, device, show_confusion=False):
    """
    Evaluate model on test set.
    
    Args:
        model: Model to evaluate
        test_loader: Test data loader
        device: Device to use
        show_confusion: Whether to compute confusion matrix
    
    Returns:
        Dictionary of evaluation results
    """
    model.eval()
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0
    
    confusion_matrix = None
    if show_confusion:
        confusion_matrix = ConfusionMatrix(num_classes=100)
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Evaluating')
        for images, targets in pbar:
            images = images.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Compute accuracy
            acc1, acc5 = topk_accuracy(outputs, targets, topk=(1, 5))
            
            # Accumulate metrics
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_top1 += acc1 * batch_size / 100.0
            total_top5 += acc5 * batch_size / 100.0
            total_samples += batch_size
            
            # Update confusion matrix
            if confusion_matrix is not None:
                confusion_matrix.update(outputs, targets)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss / total_samples,
                'top1': 100.0 * total_top1 / total_samples,
                'top5': 100.0 * total_top5 / total_samples
            })
    
    # Compute final metrics
    avg_loss = total_loss / total_samples
    avg_top1 = 100.0 * total_top1 / total_samples
    avg_top5 = 100.0 * total_top5 / total_samples
    
    results = {
        'test_loss': avg_loss,
        'test_top1_accuracy': avg_top1,
        'test_top5_accuracy': avg_top5,
        'total_samples': total_samples
    }
    
    if confusion_matrix is not None:
        results['confusion_matrix'] = confusion_matrix.get_matrix().tolist()
        results['per_class_accuracy'] = confusion_matrix.get_per_class_accuracy().tolist()
    
    return results


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Override batch size if specified
    if args.batch_size:
        config.batch_size = args.batch_size
    
    # Set random seed
    set_seed(config.seed)
    
    # Get device
    device = get_device(use_cuda=(config.device == 'cuda'))
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get config from checkpoint if available
    if 'config' in checkpoint:
        checkpoint_config = checkpoint['config']
        # Use model architecture from checkpoint
        config.model_type = checkpoint_config.model_type
        config.patch_size = checkpoint_config.patch_size
        config.embed_dim = checkpoint_config.embed_dim
        config.depth = checkpoint_config.depth
        config.num_heads = checkpoint_config.num_heads
        config.use_cnn_stem = checkpoint_config.use_cnn_stem
        config.pos_encoding_type = checkpoint_config.pos_encoding_type
        config.pool_type = checkpoint_config.pool_type
        print(f"Loaded configuration from checkpoint")
    
    # Create model
    print(f"Creating model: {config.model_type}")
    model = create_model(config)
    model = model.to(device)
    
    # Load weights
    model.load_state_dict(checkpoint['state_dict'])
    print(f"Loaded weights from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Create test data loader
    print("Loading CIFAR-100 test set...")
    dataloaders = get_dataloaders(config, val_split=0.0)
    test_loader = dataloaders['test']
    
    # Evaluate
    print("\nEvaluating on test set...")
    results = evaluate(model, test_loader, device, show_confusion=args.show_confusion)
    
    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Test Loss: {results['test_loss']:.4f}")
    print(f"Test Top-1 Accuracy: {results['test_top1_accuracy']:.2f}%")
    print(f"Test Top-5 Accuracy: {results['test_top5_accuracy']:.2f}%")
    print(f"Total Samples: {results['total_samples']}")
    print("=" * 60)
    
    # Save results
    if args.output is None:
        output_dir = os.path.join(config.log_dir, 'evaluation')
        os.makedirs(output_dir, exist_ok=True)
        checkpoint_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
        output_path = os.path.join(output_dir, f'{checkpoint_name}_results.json')
    else:
        output_path = args.output
    
    # Add checkpoint info to results
    results['checkpoint_path'] = args.checkpoint
    results['checkpoint_epoch'] = checkpoint.get('epoch', -1)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()
