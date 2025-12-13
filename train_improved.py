"""
Training script with improved configuration.
Target: 70%+ Top-1 Accuracy on CIFAR-100
"""

import os
import sys
import argparse
import time
import torch
import torch.nn as nn
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import improved config
from configs.config_vit_improved import improved_config as config
from datasets import get_dataloaders
from models.vit_cifar import create_model
from metrics import topk_accuracy, MetricsTracker
from utils import (
    set_seed, setup_logger, AverageMeter, WarmupCosineScheduler,
    save_checkpoint, count_parameters, get_device, MixupCutmix, mixup_criterion
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Improved ViT on CIFAR-100')
    parser.add_argument('--exp-name', type=str, default=None, help='Experiment name')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    return parser.parse_args()


def train_one_epoch(
    model, train_loader, criterion, optimizer, scheduler, device, epoch, config, logger, mixup_fn=None
):
    """Train for one epoch."""
    model.train()
    
    losses = AverageMeter('Loss', ':.4f')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{config.num_epochs}')
    
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = targets.to(device)
        
        # Apply Mixup/CutMix if enabled
        if mixup_fn is not None:
            images, targets = mixup_fn(images, targets)
        
        # Forward pass
        outputs = model(images)
        
        # Compute loss
        if isinstance(targets, tuple):
            loss = mixup_criterion(criterion, outputs, targets)
            targets_for_acc = targets[0]
        else:
            loss = criterion(outputs, targets)
            targets_for_acc = targets
        
        # Compute accuracy
        acc1, acc5 = topk_accuracy(outputs, targets_for_acc, topk=(1, 5))
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        
        optimizer.step()
        
        # Update metrics
        losses.update(loss.item(), images.size(0))
        top1.update(acc1, images.size(0))
        top5.update(acc5, images.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': losses.avg,
            'top1': top1.avg,
            'top5': top5.avg,
            'lr': optimizer.param_groups[0]['lr']
        })
    
    return losses.avg, top1.avg, top5.avg


def validate(model, val_loader, criterion, device, config, logger):
    """Validate model."""
    model.eval()
    
    losses = AverageMeter('Loss', ':.4f')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for images, targets in pbar:
            images = images.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Compute accuracy
            acc1, acc5 = topk_accuracy(outputs, targets, topk=(1, 5))
            
            # Update metrics
            losses.update(loss.item(), images.size(0))
            top1.update(acc1, images.size(0))
            top5.update(acc5, images.size(0))
            
            # Update progress bar
            pbar.set_postfix({
                'loss': losses.avg,
                'top1': top1.avg,
                'top5': top5.avg
            })
    
    return losses.avg, top1.avg, top5.avg


def main():
    """Main training function."""
    args = parse_args()
    
    # Override config with command line arguments
    if args.exp_name:
        config.exp_name = args.exp_name
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    if args.seed:
        config.seed = args.seed
    
    # Set random seed
    set_seed(config.seed)
    
    # Setup logger
    logger = setup_logger(config.log_dir, config.exp_name)
    logger.info(f"🚀 IMPROVED CONFIGURATION - Target: 70%+")
    logger.info(f"Experiment: {config.exp_name}")
    logger.info(f"\n{'='*60}")
    logger.info(f"KEY IMPROVEMENTS:")
    logger.info(f"  1. Model Capacity: depth={config.depth}, dim={config.embed_dim}")
    logger.info(f"  2. AutoAugment: {config.use_autoaugment}")
    logger.info(f"  3. Label Smoothing: {config.label_smoothing}")
    logger.info(f"  4. Learning Rate: {config.learning_rate}")
    logger.info(f"  5. Enhanced Dropout: drop={config.drop_rate}, drop_path={config.drop_path_rate}")
    logger.info(f"{'='*60}\n")
    
    # Get device
    device = get_device(use_cuda=(config.device == 'cuda'))
    
    # Create data loaders
    logger.info("Loading CIFAR-100 dataset...")
    dataloaders = get_dataloaders(config, val_split=0.0)
    train_loader = dataloaders['train']
    test_loader = dataloaders['test']
    
    # Create model
    logger.info(f"Creating model: {config.model_type}")
    model = create_model(config)
    model = model.to(device)
    
    # Multi-GPU support
    if torch.cuda.device_count() > 1:
        logger.info(f"Using {torch.cuda.device_count()} GPUs for training (DataParallel)")
        model = nn.DataParallel(model)
    else:
        logger.info(f"Using single GPU/CPU for training")
    
    num_params = count_parameters(model)
    logger.info(f"Model parameters: {num_params:,}")
    
    # Loss function with Label Smoothing
    label_smoothing = getattr(config, 'label_smoothing', 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if label_smoothing > 0:
        logger.info(f"Using Label Smoothing: {label_smoothing}")
    
    # Optimizer
    if config.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            weight_decay=config.weight_decay
        )
    elif config.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=0.9,
            weight_decay=config.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")
    
    # Learning rate scheduler
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=config.warmup_epochs,
        total_epochs=config.num_epochs,
        base_lr=config.learning_rate,
        min_lr=config.min_lr
    )
    
    # Mixup/CutMix
    mixup_fn = None
    if config.use_mixup or config.use_cutmix:
        mixup_fn = MixupCutmix(
            mixup_alpha=config.mixup_alpha,
            cutmix_alpha=config.cutmix_alpha,
            prob=config.mixup_prob,
            num_classes=config.num_classes
        )
        logger.info(f"Using Mixup/CutMix augmentation")
    
    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint.get('best_acc', 0.0)
    
    # Metrics tracker
    metrics_tracker = MetricsTracker()
    
    # Training loop
    logger.info("Starting training...")
    for epoch in range(start_epoch, config.num_epochs):
        # Update learning rate
        current_lr = scheduler.step(epoch)
        logger.info(f"\nEpoch {epoch}/{config.num_epochs} - LR: {current_lr:.6f}")
        
        # Train
        train_loss, train_top1, train_top5 = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device,
            epoch, config, logger, mixup_fn
        )
        
        # Validate on test set
        if (epoch + 1) % config.eval_freq == 0:
            test_loss, test_top1, test_top5 = validate(
                model, test_loader, criterion, device, config, logger
            )
            
            logger.info(
                f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Train Top-1: {train_top1:.2f}%, "
                f"Test Loss: {test_loss:.4f}, Test Top-1: {test_top1:.2f}%, Test Top-5: {test_top5:.2f}%"
            )
            
            # Update metrics
            metrics_tracker.update(
                epoch,
                train_loss=train_loss,
                train_top1=train_top1,
                train_top5=train_top5,
                val_loss=test_loss,
                val_top1=test_top1,
                val_top5=test_top5,
                learning_rate=current_lr
            )
            
            # Save checkpoint
            is_best = test_top1 > best_acc
            if is_best:
                best_acc = test_top1
                logger.info(f"🎉 New best accuracy: {best_acc:.2f}%")
            
            if (epoch + 1) % config.save_freq == 0 or is_best:
                save_checkpoint(
                    {
                        'epoch': epoch,
                        'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'best_acc': best_acc,
                        'config': config,
                    },
                    is_best=is_best,
                    checkpoint_dir=config.checkpoint_dir,
                    filename=f'checkpoint_epoch_{epoch}.pth'
                )
        else:
            logger.info(
                f"Epoch {epoch}: Train Loss: {train_loss:.4f}, "
                f"Train Top-1: {train_top1:.2f}%, Train Top-5: {train_top5:.2f}%"
            )
            
            metrics_tracker.update(
                epoch,
                train_loss=train_loss,
                train_top1=train_top1,
                train_top5=train_top5,
                learning_rate=current_lr
            )
    
    # Print summary
    metrics_tracker.print_summary()
    logger.info(f"\n🎯 Training completed! Best test accuracy: {best_acc:.2f}%")
    logger.info(f"Target was 70%+, achieved: {best_acc:.2f}%")
    logger.info(f"Improvement over baseline (64%): +{best_acc-64:.2f}%")
    
    # Save metrics history
    import json
    metrics_path = os.path.join(config.log_dir, f'{config.exp_name}_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_tracker.get_history(), f, indent=4)
    logger.info(f"Metrics saved to {metrics_path}")


if __name__ == '__main__':
    main()

