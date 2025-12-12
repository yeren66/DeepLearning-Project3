# Vision Transformer for CIFAR-100 Image Classification

A complete implementation of Vision Transformer (ViT) for image classification on CIFAR-100, trained from scratch with support for various architectural innovations and ablation studies.

## 📋 Project Overview

This project implements a Vision Transformer-based model for CIFAR-100 classification **trained entirely from scratch** (no pretrained weights). The implementation includes:

- **Flexible ViT architecture** with configurable components
- **Multiple innovation options** for ablation studies
- **Strong data augmentation** (Mixup, CutMix, AutoAugment)
- **Comprehensive training pipeline** with warmup and cosine LR scheduling
- **Evaluation and visualization tools**
- **CNN baseline** for comparison

### Key Features

✅ **No Pretrained Weights** - All models trained from scratch on CIFAR-100  
✅ **Modular Design** - Easy to modify and experiment  
✅ **Config-Driven** - All hyperparameters in one place  
✅ **Ablation Support** - Switch between architectures via config flags  
✅ **Reproducible** - Fixed seeds and documented setup  

---

## 🏗️ Project Structure

```
project3/
├── configs/
│   └── config_vit_cifar100.py       # Configuration and hyperparameters
├── models/
│   ├── __init__.py
│   ├── vit_cifar.py                 # Vision Transformer implementation
│   └── cnn_baseline.py              # CNN baseline for comparison
├── data/                             # CIFAR-100 dataset (auto-downloaded)
├── experiments/
│   ├── checkpoints/                 # Saved model checkpoints
│   └── logs/                        # Training logs and metrics
├── datasets.py                       # Dataset loading and augmentation
├── train.py                          # Training script
├── evaluate.py                       # Evaluation script
├── utils.py                          # Utility functions
├── metrics.py                        # Metrics computation
├── visualization.py                  # Visualization tools
├── README.md                         # This file
└── report_skeleton.md               # Report template
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Create virtual environment (recommended)
conda create -n vit_cifar python=3.9
conda activate vit_cifar

# Install dependencies
pip install torch torchvision tqdm matplotlib seaborn scikit-learn
```

**Dependencies:**
- Python >= 3.8
- PyTorch >= 1.10
- torchvision >= 0.11
- tqdm, matplotlib, seaborn, scikit-learn, numpy

### 2. Dataset Preparation

The CIFAR-100 dataset will be **automatically downloaded** via `torchvision` when you run the training script for the first time. It will be saved to the `data/` directory.

### 3. Training

**Default training with Vision Transformer:**
```bash
python train.py
```

**Custom experiment name:**
```bash
python train.py --exp-name vit_patch4_baseline
```

**Override hyperparameters:**
```bash
python train.py --epochs 200 --batch-size 128 --lr 1e-3
```

**Resume from checkpoint:**
```bash
python train.py --resume experiments/checkpoints/checkpoint_epoch_100.pth
```

### 4. Evaluation

```bash
python evaluate.py --checkpoint experiments/checkpoints/best.pth
```

**With confusion matrix:**
```bash
python evaluate.py --checkpoint experiments/checkpoints/best.pth --show-confusion
```

### 5. Visualization

**Plot training curves:**
```bash
python visualization.py experiments/logs/vit_cifar100_baseline_metrics.json
```

---

## ⚙️ Configuration

All hyperparameters are defined in `configs/config_vit_cifar100.py`. Key settings:

### Model Architecture
```python
model_type = 'vit'          # 'vit' or 'cnn_baseline'
patch_size = 4              # 4, 8, or 16
embed_dim = 192             # Embedding dimension
depth = 9                   # Number of transformer layers
num_heads = 3               # Number of attention heads
use_cnn_stem = True         # Use CNN stem vs pure patch embedding
pos_encoding_type = 'learnable'  # 'learnable' or 'sinusoidal'
pool_type = 'cls'           # 'cls' or 'mean'
```

### Training Settings
```python
num_epochs = 200
batch_size = 128
learning_rate = 1e-3
weight_decay = 0.05
optimizer = 'adamw'
warmup_epochs = 10
```

### Data Augmentation
```python
use_mixup = True
use_cutmix = True
use_autoaugment = False
use_cutout = True
```

---

## 🔬 Ablation Studies

The codebase is designed to facilitate ablation studies. Simply modify the config file to test different configurations:

### 1. Patch Size Ablation
```python
# In configs/config_vit_cifar100.py
config.patch_size = 4   # Test with 4, 8, 16
config.exp_name = f"vit_patch{config.patch_size}"
```

### 2. CNN Stem vs Pure Patch Embedding
```python
config.use_cnn_stem = False  # or True
config.exp_name = f"vit_cnn_stem_{config.use_cnn_stem}"
```

### 3. Data Augmentation Impact
```python
# Disable Mixup/CutMix
config.use_mixup = False
config.use_cutmix = False
config.exp_name = "vit_no_mixup"
```

### 4. Model Depth/Width
```python
config.depth = 6          # Try 6, 9, 12
config.embed_dim = 384    # Try 192, 256, 384
config.exp_name = f"vit_d{config.depth}_dim{config.embed_dim}"
```

### 5. CNN Baseline Comparison
```python
config.model_type = 'cnn_baseline'
config.exp_name = "cnn_baseline"
```

---

## 📊 Model Architecture Details

### Vision Transformer Components

1. **Patch Embedding**
   - **Linear Projection**: Direct Conv2d projection of patches
   - **CNN Stem** (optional): 3 convolutional layers before tokenization
   - Patch size 4×4 recommended for 32×32 CIFAR images

2. **Positional Encoding**
   - **Learnable**: Trainable position embeddings (default)
   - **Sinusoidal**: Fixed sin/cos positional encoding

3. **Transformer Encoder**
   - Multi-head self-attention
   - Layer normalization (pre-norm)
   - MLP with GELU activation
   - Residual connections
   - Stochastic Depth (DropPath) regularization

4. **Classification Head**
   - **CLS token pooling** (default): Use [CLS] token
   - **Global average pooling**: Average over all patch tokens

### Default Model Configuration
- **Input**: 3×32×32 RGB images
- **Patch size**: 4×4 (64 patches)
- **Embedding dim**: 192
- **Depth**: 9 transformer blocks
- **Heads**: 3
- **MLP ratio**: 4.0
- **Parameters**: ~1.5M (varies with config)

---

## 📈 Expected Results

Training from scratch on CIFAR-100 is challenging. Expected performance:

| Model | Top-1 Acc | Top-5 Acc | Params |
|-------|-----------|-----------|--------|
| ViT (patch=4, CNN stem) | ~60-65% | ~85-90% | ~1.5M |
| ViT (patch=4, pure) | ~55-60% | ~80-85% | ~1.5M |
| CNN Baseline | ~65-70% | ~88-92% | ~2M |

**Note**: Results depend heavily on:
- Training epochs (200+ recommended)
- Data augmentation strategy
- Hyperparameter tuning
- Hardware (GPU availability)

---

## 🛠️ Advanced Usage

### Custom Training Loop

You can modify `train.py` to add custom functionality:
- Different loss functions
- Custom schedulers
- Additional metrics
- TensorBoard logging

### Extending the Model

To add new model variants:
1. Create a new file in `models/`
2. Implement your model class
3. Add it to `create_model()` in `models/vit_cifar.py`
4. Set `config.model_type` to your model name

---

## 📝 Logging and Checkpoints

### Training Logs
- **Console output**: Real-time progress with tqdm
- **Log files**: `experiments/logs/<exp_name>_<timestamp>.log`
- **Metrics**: `experiments/logs/<exp_name>_metrics.json`

### Checkpoints
- **Best model**: `experiments/checkpoints/best.pth`
- **Periodic saves**: `experiments/checkpoints/checkpoint_epoch_<N>.pth`

Each checkpoint contains:
- Model state dict
- Optimizer state
- Epoch number
- Best accuracy
- Full configuration

---

## 🐛 Troubleshooting

**Out of Memory (OOM)**
- Reduce batch size: `--batch-size 64`
- Reduce model size: Set `embed_dim=128` and `depth=6`
- Use gradient accumulation (requires code modification)

**Slow Training**
- Ensure CUDA is available and being used
- Reduce `num_workers` if CPU is bottleneck
- Use mixed precision training (requires code modification)

**Poor Accuracy**
- Train for more epochs (200+)
- Enable strong augmentation (Mixup, CutMix)
- Tune learning rate and warmup
- Try CNN stem instead of pure patch embedding

---

## 📚 References

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) (ViT)
- [Training data-efficient image transformers](https://arxiv.org/abs/2012.12877) (DeiT)
- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)
- [CutMix: Regularization Strategy to Train Strong Classifiers](https://arxiv.org/abs/1905.04899)

---

## 👥 Contributing

This is a course project. Feel free to:
- Experiment with different architectures
- Add new augmentation strategies
- Implement attention visualization
- Try different training techniques

---

## 📄 License

This project is for educational purposes as part of a deep learning course.

---

## 🙏 Acknowledgments

- CIFAR-100 dataset from University of Toronto
- PyTorch team for the excellent framework
- Vision Transformer paper authors

---

**Happy Training! 🚀**
