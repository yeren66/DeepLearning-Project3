# Course Project 3: Image Classification with Vision Transformer on CIFAR-100

**Report Template**

---

## 1. Title and Team Information

**Project Title:** Image Classification with Vision Transformer on CIFAR-100

**Team Members:**
- Student 1: [Name] - [Student ID] - [Contribution]
- Student 2: [Name] - [Student ID] - [Contribution]
- Student 3: [Name] - [Student ID] - [Contribution]

**Course:** [Course Name and Code]  
**Instructor:** [Instructor Name]  
**Date:** [Submission Date]

---

## 2. Problem Description

### 2.1 Task Overview

Image classification on the CIFAR-100 dataset using a Vision Transformer-based model trained from scratch.

**Dataset:**
- **CIFAR-100**: 60,000 32×32 color images in 100 classes
  - Training set: 50,000 images
  - Test set: 10,000 images
  - 600 images per class
  - 100 fine-grained classes (20 coarse categories)

**Objective:**
- Build and train a Vision Transformer (ViT) model from scratch
- Achieve competitive Top-1 and Top-5 accuracy on the test set
- Explore architectural innovations and training techniques
- Conduct ablation studies to understand model components

**Constraints:**
- ❌ No pretrained models or weights allowed
- ✅ Any architecture based on transformers (ViT, Swin, DeiT, etc.)
- ✅ Hybrid CNN-Transformer architectures allowed
- ✅ Any data augmentation, optimizer, and regularization techniques

### 2.2 Challenges

Training vision transformers from scratch on small datasets like CIFAR-100 presents several challenges:

1. **Limited training data** (50K images) compared to ImageNet (1.2M images)
2. **Small image resolution** (32×32) - requires careful patch size selection
3. **Risk of overfitting** - transformers have high capacity
4. **Training stability** - transformers can be sensitive to initialization and learning rates

---

## 3. Model Design and Rationale

### 3.1 Architecture Overview

[Provide a high-level description of your model architecture]

**Key Design Decisions:**

1. **Patch Embedding Strategy**
   - [ ] Pure linear patch embedding
   - [ ] CNN stem before transformer
   - **Choice:** [Explain your choice and rationale]

2. **Patch Size Selection**
   - Tested patch sizes: [e.g., 4, 8, 16]
   - **Final choice:** [e.g., 4×4 patches]
   - **Rationale:** [Why this patch size works best for 32×32 images]

3. **Model Capacity**
   - Embedding dimension: [e.g., 192]
   - Number of transformer layers: [e.g., 9]
   - Number of attention heads: [e.g., 3]
   - Total parameters: [e.g., ~1.5M]
   - **Rationale:** [Balance between capacity and overfitting risk]

4. **Positional Encoding**
   - [ ] Learnable positional embeddings
   - [ ] Sinusoidal positional encoding
   - **Choice:** [Explain]

5. **Pooling Strategy**
   - [ ] CLS token pooling
   - [ ] Global average pooling
   - **Choice:** [Explain]

### 3.2 Architecture Diagram

[Insert architecture diagram here]

```
Example structure:
Input (3×32×32)
    ↓
[Patch Embedding or CNN Stem]
    ↓
Patch Tokens (N×D) + CLS Token
    ↓
Positional Encoding
    ↓
[Transformer Block 1]
├─ Multi-Head Self-Attention
├─ Layer Norm
├─ MLP
└─ Residual Connection
    ↓
[Transformer Block 2]
    ...
    ↓
[Transformer Block N]
    ↓
Layer Norm
    ↓
[Pooling: CLS or Mean]
    ↓
Classification Head
    ↓
Output (100 classes)
```

### 3.3 Innovations and Improvements

[Describe any innovations or improvements over baseline ViT]

1. **Innovation 1:** [e.g., Hybrid CNN-Transformer]
   - Description: [What it is]
   - Motivation: [Why you added it]
   - Expected benefit: [What you hoped to gain]

2. **Innovation 2:** [e.g., Stochastic Depth]
   - Description: [...]
   - Motivation: [...]
   - Expected benefit: [...]

3. **Innovation 3:** [e.g., Custom attention mechanism]
   - Description: [...]
   - Motivation: [...]
   - Expected benefit: [...]

---

## 4. Implementation Details

### 4.1 Training Configuration

**Optimizer:**
- Type: [e.g., AdamW]
- Learning rate: [e.g., 1e-3]
- Weight decay: [e.g., 0.05]
- Betas: [e.g., (0.9, 0.999)]
- Gradient clipping: [e.g., 1.0]

**Learning Rate Schedule:**
- Type: [e.g., Cosine annealing with linear warmup]
- Warmup epochs: [e.g., 10]
- Min learning rate: [e.g., 1e-6]
- Total epochs: [e.g., 200]

**Batch Size:** [e.g., 128]

### 4.2 Data Augmentation

**Training Augmentation:**
- [x] Random crop with padding
- [x] Random horizontal flip
- [x] Normalization (CIFAR-100 mean/std)
- [x] Mixup (α = [value])
- [x] CutMix (α = [value])
- [ ] AutoAugment / RandAugment
- [x] Random Erasing / Cutout

**Test Augmentation:**
- Center crop (if any)
- Normalization only

**Rationale:** [Explain why you chose these augmentation strategies]

### 4.3 Regularization

- **Dropout rate:** [e.g., 0.0]
- **Attention dropout:** [e.g., 0.0]
- **Stochastic Depth (DropPath):** [e.g., 0.1]
- **Weight decay:** [e.g., 0.05]
- **Mixup/CutMix probability:** [e.g., 0.5]

### 4.4 Training Environment

- **Hardware:** [e.g., NVIDIA RTX 3090 24GB]
- **Framework:** PyTorch [version]
- **Training time:** [e.g., ~12 hours for 200 epochs]
- **Number of runs:** [e.g., 3 runs with different seeds]

---

## 5. Experimental Results

### 5.1 Main Results

**Final Test Set Performance:**

| Metric | Value |
|--------|-------|
| Test Top-1 Accuracy | [X.XX%] |
| Test Top-5 Accuracy | [X.XX%] |
| Test Loss | [X.XXXX] |
| Total Parameters | [X.XXM] |

**Training Curves:**

[Insert training/validation loss curve here]
![Loss Curve](experiments/logs/vit_cifar100_baseline_loss_curve.png)

[Insert Top-1 accuracy curve here]
![Top-1 Accuracy](experiments/logs/vit_cifar100_baseline_top1_accuracy_curve.png)

[Insert Top-5 accuracy curve here]
![Top-5 Accuracy](experiments/logs/vit_cifar100_baseline_top5_accuracy_curve.png)

**Observations:**
- [Describe training behavior, convergence speed, overfitting signs, etc.]
- [Comment on the effectiveness of your approach]

### 5.2 Ablation Studies

#### 5.2.1 Patch Size Ablation

**Experiment:** Compare different patch sizes (4, 8, 16) with identical architecture.

| Patch Size | Patches | Top-1 Acc | Top-5 Acc | Notes |
|------------|---------|-----------|-----------|-------|
| 4×4 | 64 | [XX.X%] | [XX.X%] | [More fine-grained] |
| 8×8 | 16 | [XX.X%] | [XX.X%] | [Fewer tokens] |
| 16×16 | 4 | [XX.X%] | [XX.X%] | [Very few tokens] |

**Analysis:** [Explain which patch size works best and why]

---

#### 5.2.2 CNN Stem vs Pure Patch Embedding

**Experiment:** Compare CNN stem with pure linear patch projection.

| Embedding Type | Top-1 Acc | Top-5 Acc | Params | Notes |
|----------------|-----------|-----------|--------|-------|
| Pure Linear | [XX.X%] | [XX.X%] | [X.XXM] | [Simpler] |
| CNN Stem | [XX.X%] | [XX.X%] | [X.XXM] | [More inductive bias] |

**Analysis:** [Explain the impact of CNN stem]

---

#### 5.2.3 Data Augmentation Impact

**Experiment:** Ablate different augmentation strategies.

| Augmentation | Top-1 Acc | Top-5 Acc | Notes |
|--------------|-----------|-----------|-------|
| Basic only | [XX.X%] | [XX.X%] | [Crop + Flip] |
| + Cutout | [XX.X%] | [XX.X%] | [Random erasing] |
| + Mixup/CutMix | [XX.X%] | [XX.X%] | [Best performance] |

**Analysis:** [Explain the importance of strong augmentation]

---

#### 5.2.4 Model Depth/Width Variation

**Experiment:** Vary model capacity.

| Configuration | Depth | Embed Dim | Params | Top-1 Acc | Notes |
|---------------|-------|-----------|--------|-----------|-------|
| Small | 6 | 128 | [X.XXM] | [XX.X%] | [Underfitting?] |
| Medium | 9 | 192 | [X.XXM] | [XX.X%] | [Best balance] |
| Large | 12 | 256 | [X.XXM] | [XX.X%] | [Overfitting?] |

**Analysis:** [Discuss capacity vs. overfitting tradeoff]

---

#### 5.2.5 Comparison with CNN Baseline

**Experiment:** Compare ViT with a comparable CNN.

| Model | Architecture | Params | Top-1 Acc | Top-5 Acc |
|-------|-------------|--------|-----------|-----------|
| CNN Baseline | ResNet-style | [X.XXM] | [XX.X%] | [XX.X%] |
| Vision Transformer | ViT | [X.XXM] | [XX.X%] | [XX.X%] |

**Analysis:** [Compare ViT and CNN performance, discuss inductive biases]

---

### 5.3 Additional Analysis

#### 5.3.1 Attention Visualization

[Optional: Include attention map visualizations]

![Attention Maps](experiments/attention_visualization.png)

**Observations:** [What patterns does the model learn?]

---

#### 5.3.2 Per-Class Performance

[Optional: Analyze which classes are easy/hard]

**Top 5 Most Accurate Classes:**
1. [Class name] - [XX.X%]
2. [Class name] - [XX.X%]
3. [Class name] - [XX.X%]
4. [Class name] - [XX.X%]
5. [Class name] - [XX.X%]

**Top 5 Least Accurate Classes:**
1. [Class name] - [XX.X%]
2. [Class name] - [XX.X%]
3. [Class name] - [XX.X%]
4. [Class name] - [XX.X%]
5. [Class name] - [XX.X%]

**Analysis:** [Why are certain classes harder?]

---

#### 5.3.3 Confusion Matrix

[Optional: Include confusion matrix for detailed analysis]

![Confusion Matrix](experiments/confusion_matrix.png)

**Observations:** [Common misclassifications, similar classes confused]

---

## 6. Discussion

### 6.1 Key Findings

1. **Finding 1:** [e.g., CNN stem significantly improves performance]
   - [Detailed explanation]

2. **Finding 2:** [e.g., Small patch size crucial for CIFAR-100]
   - [Detailed explanation]

3. **Finding 3:** [e.g., Strong augmentation essential for training stability]
   - [Detailed explanation]

### 6.2 Challenges Encountered

1. **Challenge 1:** [e.g., Training instability early on]
   - **Solution:** [e.g., Added warmup period]

2. **Challenge 2:** [e.g., Overfitting after epoch 150]
   - **Solution:** [e.g., Increased weight decay and stochastic depth]

3. **Challenge 3:** [...]
   - **Solution:** [...]

### 6.3 Limitations

- [e.g., Limited computational resources prevented larger models]
- [e.g., Training time constraints limited hyperparameter search]
- [e.g., Could benefit from longer training (300+ epochs)]

### 6.4 Future Work

- [e.g., Implement knowledge distillation from larger models]
- [e.g., Try hierarchical vision transformers (Swin-like)]
- [e.g., Experiment with masked image modeling pretraining]
- [e.g., Apply to other datasets (CIFAR-10, Tiny ImageNet)]

---

## 7. Conclusion

[Summarize your work, key achievements, and lessons learned]

**Summary:**
- Successfully implemented and trained a Vision Transformer from scratch on CIFAR-100
- Achieved [XX.X%] Top-1 accuracy through [key techniques]
- Conducted comprehensive ablation studies revealing [key insights]
- Demonstrated that [main conclusion about ViTs on small datasets]

**Lessons Learned:**
- [Lesson 1]
- [Lesson 2]
- [Lesson 3]

---

## 8. Team Contribution Statement

| Team Member | Contributions | Percentage |
|-------------|---------------|------------|
| [Name 1] | [Model architecture design, implementation of transformer blocks, CNN baseline] | [33.3%] |
| [Name 2] | [Data pipeline, augmentation strategies, training loop implementation] | [33.3%] |
| [Name 3] | [Evaluation scripts, visualization tools, ablation experiments] | [33.3%] |

**Detailed Contributions:**

**[Name 1]:**
- [Specific contribution 1]
- [Specific contribution 2]
- [Specific contribution 3]

**[Name 2]:**
- [Specific contribution 1]
- [Specific contribution 2]
- [Specific contribution 3]

**[Name 3]:**
- [Specific contribution 1]
- [Specific contribution 2]
- [Specific contribution 3]

---

## 9. References

[1] Dosovitskiy, A., et al. (2020). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." *ICLR 2021*.

[2] Touvron, H., et al. (2021). "Training data-efficient image transformers & distillation through attention." *ICML 2021*.

[3] Liu, Z., et al. (2021). "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows." *ICCV 2021*.

[4] Zhang, H., et al. (2017). "mixup: Beyond Empirical Risk Minimization." *ICLR 2018*.

[5] Yun, S., et al. (2019). "CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features." *ICCV 2019*.

[6] Huang, G., et al. (2016). "Deep Networks with Stochastic Depth." *ECCV 2016*.

[7] Krizhevsky, A., & Hinton, G. (2009). "Learning multiple layers of features from tiny images." *Technical Report*.

[Add more references as needed]

---

## 10. Appendix

### A. Code Repository

**GitHub/Code Link:** [URL if applicable]

**File Structure:**
```
[Brief overview of code organization]
```

### B. Training Logs

**Sample Training Output:**
```
[Include a snippet of training logs showing epochs, loss, accuracy progression]

Epoch 0/200 - LR: 0.000100
Epoch 0/200: 100%|██████████| 391/391 [00:45<00:00, 8.52it/s, loss=4.234, top1=5.43, top5=15.67, lr=0.0001]
Epoch 0: Train Loss: 4.2340, Train Top-1: 5.43%, Test Loss: 3.9876, Test Top-1: 8.92%, Test Top-5: 23.45%

...

Epoch 199/200 - LR: 0.000001
Epoch 199/200: 100%|██████████| 391/391 [00:42<00:00, 9.21it/s, loss=0.234, top1=62.34, top5=87.21, lr=1e-06]
Epoch 199: Train Loss: 0.2340, Train Top-1: 92.34%, Test Loss: 1.2345, Test Top-1: 62.34%, Test Top-5: 87.21%
```

### C. Hyperparameter Settings

**Complete Configuration:**
```python
# From configs/config_vit_cifar100.py
model_type = 'vit'
patch_size = 4
embed_dim = 192
depth = 9
num_heads = 3
mlp_ratio = 4.0
drop_path_rate = 0.1
use_cnn_stem = True
pos_encoding_type = 'learnable'
pool_type = 'cls'

num_epochs = 200
batch_size = 128
learning_rate = 1e-3
weight_decay = 0.05
warmup_epochs = 10

use_mixup = True
use_cutmix = True
mixup_alpha = 0.8
cutmix_alpha = 1.0
```

### D. Additional Figures

[Include any additional plots, visualizations, or screenshots]

**Figure D.1:** [Description]
![Figure](path/to/figure.png)

**Figure D.2:** [Description]
![Figure](path/to/figure.png)

---

**End of Report**
