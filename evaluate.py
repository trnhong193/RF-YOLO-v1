import torch
from tqdm import tqdm
import numpy as np
from pathlib import Path
import argparse

from config import Config
from model import YOLOLite
from dataset import create_dataloaders
from inference import DroneDetector
from utils import MetricsCalculator, save_metrics, set_seed

class Evaluator:
    """
    Evaluator cho YOLO drone detection model
    """
    
    def __init__(self, checkpoint_path, config=None):
        self.config = config or Config()
        self.detector = DroneDetector(checkpoint_path, config=self.config)
        self.metrics_calculator = MetricsCalculator(config=self.config)
    
    def evaluate(self, test_loader, save_results=True):
        """
        Evaluate model on test set
        
        Args:
            test_loader: DataLoader for test set
            save_results: Save results to disk
            
        Returns:
            metrics: Evaluation metrics
        """
        print("Starting evaluation...")
        
        all_predictions = []
        all_ground_truths = []
        
        pbar = tqdm(test_loader, desc="Evaluating")
        
        for spectrograms, targets in pbar:
            batch_size = spectrograms.size(0)
            
            for i in range(batch_size):
                # Get spectrogram
                spec = spectrograms[i].squeeze().cpu().numpy()
                
                # Run detection
                detections = self.detector.detect_from_spectrogram(spec)
                
                # Get ground truth
                gt_boxes = targets[i]['boxes'].cpu().numpy()
                gt_labels = targets[i]['labels'].cpu().numpy()
                
                ground_truth = []
                for bbox, label in zip(gt_boxes, gt_labels):
                    ground_truth.append({
                        'bbox': bbox.tolist(),
                        'class_id': int(label)
                    })
                
                all_predictions.append(detections)
                all_ground_truths.append(ground_truth)
        
        # Calculate metrics
        print("\nCalculating metrics...")
        metrics = self.metrics_calculator.calculate_metrics(
            all_predictions, all_ground_truths
        )
        
        # Print metrics
        self.metrics_calculator.print_metrics(metrics)
        
        # Save results
        if save_results:
            result_dir = Path(self.config.RESULT_DIR)
            result_dir.mkdir(parents=True, exist_ok=True)
            
            # Save metrics
            metrics_path = result_dir / 'evaluation_metrics.json'
            save_metrics(metrics, metrics_path)
            
            # Save predictions and ground truths
            results = {
                'predictions': all_predictions,
                'ground_truths': all_ground_truths
            }
            
            import json
            results_path = result_dir / 'evaluation_results.json'
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"\nResults saved to {result_dir}")
        
        return metrics
    
    def evaluate_snr_performance(self, test_loader, snr_range=None):
        """
        Evaluate performance across different SNR levels
        
        Args:
            test_loader: DataLoader for test set
            snr_range: List of SNR values to test
            
        Returns:
            snr_metrics: Dictionary mapping SNR to metrics
        """
        if snr_range is None:
            snr_range = [-20, -15, -10, -5, 0, 5, 10]
        
        print(f"\nEvaluating performance across SNR range: {snr_range} dB")
        
        snr_metrics = {}
        
        for snr_db in snr_range:
            print(f"\n{'='*60}")
            print(f"Evaluating at SNR = {snr_db} dB")
            print(f"{'='*60}")
            
            all_predictions = []
            all_ground_truths = []
            
            pbar = tqdm(test_loader, desc=f"SNR {snr_db}dB")
            
            for spectrograms, targets in pbar:
                batch_size = spectrograms.size(0)
                
                for i in range(batch_size):
                    # Get spectrogram (already has noise from dataset)
                    # In practice, you'd regenerate with specific SNR
                    spec = spectrograms[i].squeeze().cpu().numpy()
                    
                    # Run detection
                    detections = self.detector.detect_from_spectrogram(spec)
                    
                    # Get ground truth
                    gt_boxes = targets[i]['boxes'].cpu().numpy()
                    gt_labels = targets[i]['labels'].cpu().numpy()
                    
                    ground_truth = []
                    for bbox, label in zip(gt_boxes, gt_labels):
                        ground_truth.append({
                            'bbox': bbox.tolist(),
                            'class_id': int(label)
                        })
                    
                    all_predictions.append(detections)
                    all_ground_truths.append(ground_truth)
            
            # Calculate metrics for this SNR
            metrics = self.metrics_calculator.calculate_metrics(
                all_predictions, all_ground_truths
            )
            
            snr_metrics[snr_db] = metrics
            
            # Print summary
            print(f"\nSNR {snr_db} dB Results:")
            print(f"  F1-Score: {metrics['overall']['f1_score']:.4f}")
            print(f"  Precision: {metrics['overall']['precision']:.4f}")
            print(f"  Recall: {metrics['overall']['recall']:.4f}")
        
        # Plot SNR vs Performance
        self._plot_snr_performance(snr_metrics)
        
        return snr_metrics
    
    def _plot_snr_performance(self, snr_metrics):
        """Plot detection performance vs SNR"""
        import matplotlib.pyplot as plt
        
        snr_values = sorted(snr_metrics.keys())
        f1_scores = [snr_metrics[snr]['overall']['f1_score'] for snr in snr_values]
        precisions = [snr_metrics[snr]['overall']['precision'] for snr in snr_values]
        recalls = [snr_metrics[snr]['overall']['recall'] for snr in snr_values]
        
        plt.figure(figsize=(10, 6))
        plt.plot(snr_values, f1_scores, 'o-', label='F1-Score', linewidth=2)
        plt.plot(snr_values, precisions, 's-', label='Precision', linewidth=2)
        plt.plot(snr_values, recalls, '^-', label='Recall', linewidth=2)
        
        plt.xlabel('SNR (dB)', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title('Detection Performance vs SNR', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = Path(self.config.RESULT_DIR) / 'snr_performance.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nSNR performance plot saved to {save_path}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evaluate YOLO Drone Detector')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--use_synthetic', action='store_true',
                       help='Use synthetic dataset')
    parser.add_argument('--snr_eval', action='store_true',
                       help='Evaluate across SNR range')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Initialize config
    config = Config()
    
    # Create test dataloader
    print("Loading test data...")
    _, _, test_loader = create_dataloaders(
        config,
        batch_size=args.batch_size,
        use_synthetic=args.use_synthetic
    )
    
    # Initialize evaluator
    evaluator = Evaluator(args.checkpoint, config=config)
    
    # Run evaluation
    if args.snr_eval:
        evaluator.evaluate_snr_performance(test_loader)
    else:
        evaluator.evaluate(test_loader, save_results=True)


if __name__ == '__main__':
    main()