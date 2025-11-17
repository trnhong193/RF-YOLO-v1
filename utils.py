import torch
import numpy as np
import random
from pathlib import Path
import json
import matplotlib.pyplot as plt

class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, filename):
    """Save checkpoint to file"""
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")


def load_checkpoint(filename, device):
    """Load checkpoint from file"""
    checkpoint = torch.load(filename, map_location=device)
    return checkpoint


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def plot_training_history(history, save_path=None):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss plots
    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Validation')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Coordinate loss
    axes[0, 1].plot(history['train_coord_loss'], label='Train')
    axes[0, 1].plot(history['val_coord_loss'], label='Validation')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Coordinate Loss')
    axes[0, 1].set_title('Coordinate Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Confidence loss
    axes[1, 0].plot(history['train_conf_loss'], label='Train')
    axes[1, 0].plot(history['val_conf_loss'], label='Validation')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Confidence Loss')
    axes[1, 0].set_title('Confidence Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Classification loss
    axes[1, 1].plot(history['train_class_loss'], label='Train')
    axes[1, 1].plot(history['val_class_loss'], label='Validation')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Classification Loss')
    axes[1, 1].set_title('Classification Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def format_time(seconds):
    """Format seconds to readable time string"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class MetricsCalculator:
    """Calculate detection and classification metrics"""
    
    def __init__(self, config):
        self.config = config
        self.iou_threshold = config.IOU_THRESHOLD
    
    def calculate_metrics(self, predictions, ground_truths):
        """
        Calculate precision, recall, F1-score, mAP
        
        Args:
            predictions: List of predictions for each sample
            ground_truths: List of ground truths for each sample
            
        Returns:
            metrics: Dictionary containing all metrics
        """
        # Initialize counters
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        
        # Per-class metrics
        class_tp = {i: 0 for i in range(self.config.NUM_CLASSES)}
        class_fp = {i: 0 for i in range(self.config.NUM_CLASSES)}
        class_fn = {i: 0 for i in range(self.config.NUM_CLASSES)}
        
        # Process each sample
        for pred_list, gt_list in zip(predictions, ground_truths):
            matched_gt = set()
            
            # Match predictions with ground truths
            for pred in pred_list:
                pred_bbox = pred['bbox']
                pred_class = pred['class_id']
                
                best_iou = 0
                best_gt_idx = -1
                
                # Find best matching ground truth
                for gt_idx, gt in enumerate(gt_list):
                    if gt_idx in matched_gt:
                        continue
                    
                    gt_bbox = gt['bbox']
                    gt_class = gt['class_id']
                    
                    # Only match if same class
                    if pred_class != gt_class:
                        continue
                    
                    iou = self._calculate_iou(pred_bbox, gt_bbox)
                    
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                
                # Check if match is valid
                if best_iou >= self.iou_threshold:
                    # True positive
                    true_positives += 1
                    class_tp[pred_class] += 1
                    matched_gt.add(best_gt_idx)
                else:
                    # False positive
                    false_positives += 1
                    class_fp[pred_class] += 1
            
            # Count false negatives (unmatched ground truths)
            for gt_idx, gt in enumerate(gt_list):
                if gt_idx not in matched_gt:
                    false_negatives += 1
                    class_fn[gt['class_id']] += 1
        
        # Calculate overall metrics
        precision = true_positives / (true_positives + false_positives + 1e-6)
        recall = true_positives / (true_positives + false_negatives + 1e-6)
        f1_score = 2 * precision * recall / (precision + recall + 1e-6)
        
        # Calculate per-class metrics
        class_metrics = {}
        for class_id in range(self.config.NUM_CLASSES):
            class_name = self.config.IDX_TO_CLASS[class_id]
            
            tp = class_tp[class_id]
            fp = class_fp[class_id]
            fn = class_fn[class_id]
            
            class_precision = tp / (tp + fp + 1e-6)
            class_recall = tp / (tp + fn + 1e-6)
            class_f1 = 2 * class_precision * class_recall / (class_precision + class_recall + 1e-6)
            
            class_metrics[class_name] = {
                'precision': class_precision,
                'recall': class_recall,
                'f1_score': class_f1,
                'tp': tp,
                'fp': fp,
                'fn': fn
            }
        
        metrics = {
            'overall': {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'true_positives': true_positives,
                'false_positives': false_positives,
                'false_negatives': false_negatives
            },
            'per_class': class_metrics
        }
        
        return metrics
    
    def _calculate_iou(self, box1, box2):
        """Calculate IoU between two boxes"""
        # Convert [x_center, y_center, w, h] to [x1, y1, x2, y2]
        box1_x1 = box1[0] - box1[2] / 2
        box1_y1 = box1[1] - box1[3] / 2
        box1_x2 = box1[0] + box1[2] / 2
        box1_y2 = box1[1] + box1[3] / 2
        
        box2_x1 = box2[0] - box2[2] / 2
        box2_y1 = box2[1] - box2[3] / 2
        box2_x2 = box2[0] + box2[2] / 2
        box2_y2 = box2[1] + box2[3] / 2
        
        # Intersection
        inter_x1 = max(box1_x1, box2_x1)
        inter_y1 = max(box1_y1, box2_y1)
        inter_x2 = min(box1_x2, box2_x2)
        inter_y2 = min(box1_y2, box2_y2)
        
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        
        # Union
        box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
        box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
        union_area = box1_area + box2_area - inter_area
        
        iou = inter_area / (union_area + 1e-6)
        
        return iou
    
    def print_metrics(self, metrics):
        """Pretty print metrics"""
        print("\n" + "="*60)
        print("DETECTION AND CLASSIFICATION METRICS")
        print("="*60)
        
        # Overall metrics
        overall = metrics['overall']
        print("\nOverall Metrics:")
        print(f"  Precision: {overall['precision']:.4f}")
        print(f"  Recall:    {overall['recall']:.4f}")
        print(f"  F1-Score:  {overall['f1_score']:.4f}")
        print(f"  True Positives:  {overall['true_positives']}")
        print(f"  False Positives: {overall['false_positives']}")
        print(f"  False Negatives: {overall['false_negatives']}")
        
        # Per-class metrics
        print("\nPer-Class Metrics:")
        print("-"*60)
        print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-"*60)
        
        for class_name, class_metrics in metrics['per_class'].items():
            print(f"{class_name:<20} {class_metrics['precision']:<12.4f} "
                  f"{class_metrics['recall']:<12.4f} {class_metrics['f1_score']:<12.4f}")
        
        print("="*60 + "\n")


def save_metrics(metrics, save_path):
    """Save metrics to JSON file"""
    # Convert numpy types to Python types
    def convert_types(obj):
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    metrics_serializable = convert_types(metrics)
    
    with open(save_path, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)
    
    print(f"Metrics saved to {save_path}")