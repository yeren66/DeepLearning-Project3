"""
Quick test script to verify the project setup and basic functionality.
Tests model instantiation, dataset loading, and forward pass.
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from configs.config_vit_cifar100 import config
from models.vit_cifar import create_model
from datasets import get_dataloaders
from utils import set_seed, count_parameters


def test_model_creation():
    """Test if model can be created successfully."""
    print("\n" + "="*60)
    print("Test 1: Model Creation")
    print("="*60)
    
    try:
        model = create_model(config)
        num_params = count_parameters(model)
        print(f"✓ Vision Transformer created successfully")
        print(f"  - Model type: {config.model_type}")
        print(f"  - Patch size: {config.patch_size}")
        print(f"  - Embedding dim: {config.embed_dim}")
        print(f"  - Depth: {config.depth}")
        print(f"  - Heads: {config.num_heads}")
        print(f"  - Parameters: {num_params:,}")
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False


def test_forward_pass():
    """Test if model forward pass works."""
    print("\n" + "="*60)
    print("Test 2: Forward Pass")
    print("="*60)
    
    try:
        set_seed(42)
        model = create_model(config)
        model.eval()
        
        # Create dummy input
        batch_size = 4
        x = torch.randn(batch_size, 3, 32, 32)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        print(f"✓ Forward pass successful")
        print(f"  - Input shape: {x.shape}")
        print(f"  - Output shape: {output.shape}")
        print(f"  - Expected output: ({batch_size}, {config.num_classes})")
        
        assert output.shape == (batch_size, config.num_classes), "Output shape mismatch!"
        print(f"✓ Output shape is correct")
        
        return True
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset_loading():
    """Test if CIFAR-100 dataset can be loaded."""
    print("\n" + "="*60)
    print("Test 3: Dataset Loading")
    print("="*60)
    
    try:
        # Temporarily reduce batch size for faster testing
        original_batch_size = config.batch_size
        config.batch_size = 16
        
        dataloaders = get_dataloaders(config, val_split=0.0)
        train_loader = dataloaders['train']
        test_loader = dataloaders['test']
        
        print(f"✓ Dataset loaded successfully")
        print(f"  - Train batches: {len(train_loader)}")
        print(f"  - Test batches: {len(test_loader)}")
        
        # Test getting a batch
        images, labels = next(iter(train_loader))
        print(f"✓ Batch retrieval successful")
        print(f"  - Batch images shape: {images.shape}")
        print(f"  - Batch labels shape: {labels.shape}")
        
        # Restore batch size
        config.batch_size = original_batch_size
        
        return True
    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_cnn_baseline():
    """Test CNN baseline model."""
    print("\n" + "="*60)
    print("Test 4: CNN Baseline Model")
    print("="*60)
    
    try:
        # Create CNN baseline
        from configs.config_vit_cifar100 import get_cnn_baseline_config
        cnn_config = get_cnn_baseline_config()
        
        model = create_model(cnn_config)
        num_params = count_parameters(model)
        
        print(f"✓ CNN baseline created successfully")
        print(f"  - Parameters: {num_params:,}")
        
        # Test forward pass
        x = torch.randn(4, 3, 32, 32)
        with torch.no_grad():
            output = model(x)
        
        print(f"✓ CNN forward pass successful")
        print(f"  - Output shape: {output.shape}")
        
        return True
    except Exception as e:
        print(f"✗ CNN baseline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_different_configs():
    """Test different model configurations."""
    print("\n" + "="*60)
    print("Test 5: Configuration Variations")
    print("="*60)
    
    try:
        from configs.config_vit_cifar100 import (
            get_patch_size_ablation_config,
            get_cnn_stem_ablation_config
        )
        
        # Test different patch sizes
        for patch_size in [4, 8]:
            cfg = get_patch_size_ablation_config(patch_size)
            model = create_model(cfg)
            print(f"✓ Patch size {patch_size} config works")
        
        # Test CNN stem vs no CNN stem
        for use_stem in [True, False]:
            cfg = get_cnn_stem_ablation_config(use_stem)
            model = create_model(cfg)
            print(f"✓ CNN stem={use_stem} config works")
        
        return True
    except Exception as e:
        print(f"✗ Config variation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("VISION TRANSFORMER CIFAR-100 PROJECT - SETUP TEST")
    print("="*60)
    
    set_seed(42)
    
    results = []
    
    # Run tests
    results.append(("Model Creation", test_model_creation()))
    results.append(("Forward Pass", test_forward_pass()))
    results.append(("Dataset Loading", test_dataset_loading()))
    results.append(("CNN Baseline", test_cnn_baseline()))
    results.append(("Config Variations", test_different_configs()))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
    
    total_passed = sum(1 for _, passed in results if passed)
    total_tests = len(results)
    
    print("\n" + "="*60)
    print(f"Results: {total_passed}/{total_tests} tests passed")
    print("="*60)
    
    if total_passed == total_tests:
        print("\n✓ All tests passed! The project is ready to use.")
        print("\nNext steps:")
        print("  1. Run training: python train.py")
        print("  2. Adjust hyperparameters in configs/config_vit_cifar100.py")
        print("  3. See README.md for more information")
    else:
        print(f"\n✗ {total_tests - total_passed} test(s) failed. Please check the errors above.")
    
    print()


if __name__ == '__main__':
    main()
