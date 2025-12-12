"""
Metrics computation functions.
"""

import torch
import numpy as np
from typing import Tuple, List
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix


def topk_accuracy(
    output: torch.Tensor,
    target: torch.Tensor,
    topk: Tuple[int, ...] = (1, 5)
) -> List[float]:
    """
    Computes the accuracy over the k top predictions.
    
    Args:
        output: Model predictions (batch_size, num_classes)
        target: Ground truth labels (batch_size,)
        topk: Tuple of k values for top-k accuracy
    
    Returns:
        List of top-k accuracies
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        # Get top-k predictions
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()  # (maxk, batch_size)
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        
        return res


class ConfusionMatrix:
    """
    Confusion matrix tracker for classification tasks.
    """
    
    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()
    
    def reset(self):
        """Reset the confusion matrix."""
        self.matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        Update confusion matrix with new predictions.
        
        Args:
            predictions: Model predictions (batch_size,) or (batch_size, num_classes)
            targets: Ground truth labels (batch_size,)
        """
        if predictions.dim() == 2:
            predictions = predictions.argmax(dim=1)
        
        predictions = predictions.cpu().numpy()
        targets = targets.cpu().numpy()
        
        # Update matrix
        for t, p in zip(targets, predictions):
            self.matrix[t, p] += 1
    
    def get_matrix(self) -> np.ndarray:
        """Get the confusion matrix."""
        return self.matrix
    
    def get_accuracy(self) -> float:
        """Get overall accuracy."""
        return 100.0 * np.trace(self.matrix) / np.sum(self.matrix)
    
    def get_per_class_accuracy(self) -> np.ndarray:
        """Get per-class accuracy."""
        per_class_acc = np.zeros(self.num_classes)
        for i in range(self.num_classes):
            if self.matrix[i, :].sum() > 0:
                per_class_acc[i] = 100.0 * self.matrix[i, i] / self.matrix[i, :].sum()
        return per_class_acc
    
    def compute_sklearn_matrix(
        self,
        predictions: np.ndarray,
        targets: np.ndarray
    ) -> np.ndarray:
        """
        Compute confusion matrix using sklearn (alternative method).
        
        Args:
            predictions: Predicted classes
            targets: True classes
        
        Returns:
            Confusion matrix
        """
        return sklearn_confusion_matrix(targets, predictions, labels=range(self.num_classes))


class MetricsTracker:
    """
    Track and store metrics during training and evaluation.
    """
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'train_top1': [],
            'train_top5': [],
            'val_loss': [],
            'val_top1': [],
            'val_top5': [],
            'learning_rate': [],
        }
    
    def update(self, epoch: int, **kwargs):
        """
        Update metrics for the given epoch.
        
        Args:
            epoch: Current epoch number
            **kwargs: Metric names and values
        """
        for key, value in kwargs.items():
            if key in self.history:
                # Ensure the history list has enough entries
                while len(self.history[key]) < epoch:
                    self.history[key].append(None)
                
                if len(self.history[key]) == epoch:
                    self.history[key].append(value)
                else:
                    self.history[key][epoch] = value
    
    def get_history(self) -> dict:
        """Get the complete history."""
        return self.history
    
    def get_best_epoch(self, metric: str = 'val_top1') -> Tuple[int, float]:
        """
        Get the epoch with the best metric value.
        
        Args:
            metric: Metric name to use for comparison
        
        Returns:
            Tuple of (best_epoch, best_value)
        """
        if metric not in self.history or not self.history[metric]:
            return -1, 0.0
        
        values = [v for v in self.history[metric] if v is not None]
        if not values:
            return -1, 0.0
        
        best_value = max(values)
        best_epoch = self.history[metric].index(best_value)
        return best_epoch, best_value
    
    def print_summary(self):
        """Print a summary of the best results."""
        best_epoch, best_acc = self.get_best_epoch('val_top1')
        if best_epoch >= 0:
            print(f"\n{'='*60}")
            print(f"Best Validation Accuracy: {best_acc:.2f}% at Epoch {best_epoch}")
            print(f"{'='*60}")
