"""
CIFAR-100 dataset loading and data augmentation.
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from typing import Dict, Tuple


def get_transforms(config, is_train: bool = True):
    """
    Get data transforms for CIFAR-100.
    
    Args:
        config: Configuration object
        is_train: Whether to use training augmentation
    
    Returns:
        Composed transforms
    """
    if is_train:
        transform_list = []
        
        # Random crop with padding
        if config.random_crop_padding > 0:
            transform_list.append(
                transforms.RandomCrop(config.img_size, padding=config.random_crop_padding)
            )
        
        # Random horizontal flip
        if config.random_horizontal_flip:
            transform_list.append(transforms.RandomHorizontalFlip())
        
        # AutoAugment
        if config.use_autoaugment:
            transform_list.append(transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10))
        
        # RandAugment
        if config.use_randaugment:
            transform_list.append(transforms.RandAugment())
        
        # Convert to tensor
        transform_list.append(transforms.ToTensor())
        
        # Cutout / RandomErasing
        if config.use_cutout:
            transform_list.append(
                transforms.RandomErasing(
                    p=0.5,
                    scale=(0.02, 0.33),
                    ratio=(0.3, 3.3),
                    value=0,
                    inplace=False
                )
            )
        
        # Normalization
        transform_list.append(transforms.Normalize(config.mean, config.std))
        
        transform = transforms.Compose(transform_list)
    else:
        # Test transforms: only convert to tensor and normalize
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(config.mean, config.std)
        ])
    
    return transform


def get_dataloaders(config, val_split: float = 0.0) -> Dict[str, DataLoader]:
    """
    Create CIFAR-100 data loaders.
    
    Args:
        config: Configuration object
        val_split: Fraction of training data to use for validation (0.0 means no validation split)
    
    Returns:
        Dictionary containing 'train', 'val' (optional), and 'test' data loaders
    """
    # Get transforms
    train_transform = get_transforms(config, is_train=True)
    test_transform = get_transforms(config, is_train=False)
    
    # Load CIFAR-100 dataset
    train_dataset = torchvision.datasets.CIFAR100(
        root=config.data_dir,
        train=True,
        download=True,
        transform=train_transform
    )
    
    test_dataset = torchvision.datasets.CIFAR100(
        root=config.data_dir,
        train=False,
        download=True,
        transform=test_transform
    )
    
    # Optionally split training data into train and validation
    val_loader = None
    if val_split > 0:
        train_size = int((1 - val_split) * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_subset, val_subset = random_split(
            train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(config.seed)
        )
        
        # Create validation dataset with test transforms
        val_dataset = torchvision.datasets.CIFAR100(
            root=config.data_dir,
            train=True,
            download=False,
            transform=test_transform
        )
        val_dataset = torch.utils.data.Subset(val_dataset, val_subset.indices)
        
        train_dataset = train_subset
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    dataloaders = {
        'train': train_loader,
        'test': test_loader
    }
    
    if val_loader is not None:
        dataloaders['val'] = val_loader
    
    # Print dataset information
    print(f"\nDataset Information:")
    print(f"  Training samples: {len(train_dataset)}")
    if val_loader is not None:
        print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Number of classes: {config.num_classes}")
    print(f"  Image size: {config.img_size}x{config.img_size}")
    print(f"  Batch size: {config.batch_size}\n")
    
    return dataloaders
