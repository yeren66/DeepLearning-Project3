| 实验配置 | Top-1 Acc. | Top-5 Acc. | 说明 |
|---------|-----------|-----------|------|
| 完整改进模型 | 70.49% | 91.90% | Depth=10, Dim=224, AutoAug, Dropout |
| 基线模型 | 67.41% | 88.34% | Depth=9, Dim=192, 无AutoAug |
| +AutoAugment | 70.30% | 91.39% | 基线 + AutoAugment |
| +大模型 | 68.72% | 88.66% | 基线 + Depth=10, Dim=224 |
| 无CNN Stem | 65.27% | 88.81% | 完整模型但无CNN Stem |
| CNN基线 | 79.47% | 95.15% | ResNet风格CNN |
