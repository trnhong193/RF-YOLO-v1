import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from config import Config
from model import YOLOLite, compute_iou
from signal_processing import SignalProcessor
from utils import load_checkpoint

class DroneDetector:
    """
    Detector cho UAV/Drone signals
    """
    
    def __init__(self, checkpoint_path, config=None, device=None):
        self.config = config or Config()
        self.device = device or self.config.DEVICE
        
        # Load model
        print(f"Loading model from {checkpoint_path}")
        self.model = YOLOLite(config=self.config).to(self.device)
        
        checkpoint = load_checkpoint(checkpoint_path, self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Initialize signal processor
        self.signal_processor = SignalProcessor(config=self.config)
        
        print("Detector initialized successfully")
    
    def detect_from_iq(self, iq_samples, sample_rate, band='2.4GHz'):
        """
        Phát hiện và phân loại từ tín hiệu IQ
        
        Args:
            iq_samples: Complex IQ samples
            sample_rate: Sampling rate
            band: Frequency band
            
        Returns:
            detections: List of detections với format:
                [{
                    'bbox': [x, y, w, h],
                    'confidence': float,
                    'class': str,
                    'class_id': int,
                    'features': dict
                }, ...]
        """
        # Convert IQ to spectrogram
        spectrogram = self.signal_processor.iq_to_spectrogram(
            iq_samples,
            sample_rate=sample_rate,
            normalize=True
        )
        
        # Detect from spectrogram
        detections = self.detect_from_spectrogram(spectrogram, sample_rate)
        
        return detections, spectrogram
    
    def detect_from_spectrogram(self, spectrogram, sample_rate=None):
        """
        Phát hiện và phân loại từ spectrogram
        
        Args:
            spectrogram: Numpy array (H, W)
            sample_rate: Sampling rate (for feature extraction)
            
        Returns:
            detections: List of detections
        """
        # Convert to tensor
        spec_tensor = torch.FloatTensor(spectrogram).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        spec_tensor = spec_tensor.to(self.device)
        
        # Forward pass
        with torch.no_grad():
            predictions = self.model(spec_tensor)  # (1, S, S, B*5+C)
        
        # Decode predictions
        detections = self._decode_predictions(
            predictions[0],  # Remove batch dimension
            conf_threshold=self.config.CONF_THRESHOLD
        )
        
        # Non-maximum suppression
        detections = self._nms(detections, self.config.NMS_THRESHOLD)
        
        # Extract features
        if sample_rate and self.config.EXTRACT_FEATURES:
            for det in detections:
                features = self.signal_processor.extract_signal_features(
                    spectrogram,
                    det['bbox'],
                    sample_rate
                )
                det['features'] = features
        
        return detections
    
    def _decode_predictions(self, predictions, conf_threshold=0.4):
        """
        Decode YOLO predictions thành bounding boxes
        
        Args:
            predictions: Tensor (S, S, B*5+C)
            conf_threshold: Confidence threshold
            
        Returns:
            detections: List of detections
        """
        S = self.config.GRID_SIZE
        B = self.config.NUM_BOXES
        C = self.config.NUM_CLASSES
        
        detections = []
        
        # Iterate through grid cells
        for i in range(S):
            for j in range(S):
                cell_pred = predictions[j, i]  # (B*5+C,)
                
                # Check each bounding box
                for b in range(B):
                    start_idx = b * 5
                    
                    confidence = cell_pred[start_idx].item()
                    
                    # Filter by confidence threshold
                    if confidence < conf_threshold:
                        continue
                    
                    # Extract box coordinates (relative to cell)
                    x_cell = cell_pred[start_idx + 1].item()
                    y_cell = cell_pred[start_idx + 2].item()
                    w = cell_pred[start_idx + 3].item()
                    h = cell_pred[start_idx + 4].item()
                    
                    # Convert to absolute coordinates (normalized [0, 1])
                    x_center = (i + x_cell) / S
                    y_center = (j + y_cell) / S
                    
                    # Extract class probabilities
                    class_offset = B * 5
                    class_probs = cell_pred[class_offset:class_offset + C]
                    class_id = torch.argmax(class_probs).item()
                    class_prob = class_probs[class_id].item()
                    
                    # Final confidence score
                    final_confidence = confidence * class_prob
                    
                    # Create detection
                    detection = {
                        'bbox': [x_center, y_center, w, h],
                        'confidence': final_confidence,
                        'class_id': class_id,
                        'class': self.config.IDX_TO_CLASS[class_id],
                        'raw_confidence': confidence,
                        'class_prob': class_prob
                    }
                    
                    detections.append(detection)
        
        return detections
    
    def _nms(self, detections, iou_threshold=0.5):
        """
        Non-Maximum Suppression
        
        Args:
            detections: List of detections
            iou_threshold: IoU threshold for suppression
            
        Returns:
            filtered_detections: List of detections after NMS
        """
        if len(detections) == 0:
            return []
        
        # Sort by confidence
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        filtered_detections = []
        
        while len(detections) > 0:
            # Take detection with highest confidence
            best_det = detections[0]
            filtered_detections.append(best_det)
            detections = detections[1:]
            
            # Filter out overlapping detections
            remaining = []
            for det in detections:
                # Calculate IoU
                iou = self._calculate_iou(best_det['bbox'], det['bbox'])
                
                # Keep if IoU is below threshold or different class
                if iou < iou_threshold or det['class_id'] != best_det['class_id']:
                    remaining.append(det)
            
            detections = remaining
        
        return filtered_detections
    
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
    
    def visualize_detections(self, spectrogram, detections, save_path=None, 
                            title="Drone Signal Detection"):
        """
        Visualize detections on spectrogram
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Display spectrogram
        ax.imshow(spectrogram, aspect='auto', origin='lower', 
                 cmap='viridis', interpolation='nearest')
        ax.set_xlabel('Time Steps', fontsize=12)
        ax.set_ylabel('Frequency Bins', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        H, W = spectrogram.shape
        
        # Draw detections
        colors = plt.cm.rainbow(np.linspace(0, 1, self.config.NUM_CLASSES))
        
        for det in detections:
            bbox = det['bbox']
            class_id = det['class_id']
            class_name = det['class']
            confidence = det['confidence']
            
            # Convert normalized coordinates to pixels
            x_center = bbox[0] * W
            y_center = bbox[1] * H
            width = bbox[2] * W
            height = bbox[3] * H
            
            # Bottom-left corner
            x1 = x_center - width / 2
            y1 = y_center - height / 2
            
            # Draw rectangle
            rect = Rectangle(
                (x1, y1), width, height,
                linewidth=2,
                edgecolor=colors[class_id],
                facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add label
            label = f'{class_name}: {confidence:.2f}'
            ax.text(
                x1, y1 - 3,
                label,
                color='white',
                fontsize=10,
                fontweight='bold',
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    facecolor=colors[class_id],
                    alpha=0.7,
                    edgecolor='white'
                )
            )
            
            # Add features if available
            if 'features' in det:
                features = det['features']
                feature_text = f"BW: {features['bw']/1e6:.1f}MHz\n"
                feature_text += f"SNR: {features['snr']:.1f}dB"
                
                ax.text(
                    x1, y1 + height + 10,
                    feature_text,
                    color='white',
                    fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.5)
                )
        
        # Add colorbar
        cbar = plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Magnitude (dB)', fontsize=10)
        
        # Add legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color=colors[i], lw=2, label=self.config.IDX_TO_CLASS[i])
            for i in range(min(self.config.NUM_CLASSES, len(detections)))
        ]
        if legend_elements:
            ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def save_detections(self, detections, save_path):
        """Save detections to JSON file"""
        # Convert numpy types to Python types
        detections_serializable = []
        for det in detections:
            det_copy = det.copy()
            if 'features' in det_copy:
                features = det_copy['features']
                det_copy['features'] = {
                    k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                    for k, v in features.items()
                }
            detections_serializable.append(det_copy)
        
        with open(save_path, 'w') as f:
            json.dump(detections_serializable, f, indent=2)
        
        print(f"Saved detections to {save_path}")


def demo_detection():
    """Demo detection with synthetic signal"""
    from dataset import SyntheticDroneDataset
    
    config = Config()
    
    # Create synthetic dataset
    print("Creating synthetic test signal...")
    dataset = SyntheticDroneDataset(num_samples=1, mode='test', config=config)
    spectrogram, target = dataset[0]
    
    # Initialize detector
    checkpoint_path = config.CHECKPOINT_DIR / 'best_model.pth'
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train the model first using train.py")
        return
    
    detector = DroneDetector(checkpoint_path, config=config)
    
    # Detect
    print("Running detection...")
    spectrogram_np = spectrogram.squeeze().numpy()
    detections = detector.detect_from_spectrogram(spectrogram_np, sample_rate=200e6)
    
    print(f"\nDetected {len(detections)} objects:")
    for i, det in enumerate(detections):
        print(f"\n  Detection {i+1}:")
        print(f"    Class: {det['class']}")
        print(f"    Confidence: {det['confidence']:.3f}")
        print(f"    BBox: {det['bbox']}")
        if 'features' in det:
            print(f"    Features: {det['features']}")
    
    # Visualize
    save_path = config.RESULT_DIR / 'detection_demo.png'
    detector.visualize_detections(
        spectrogram_np,
        detections,
        save_path=save_path,
        title="Demo: Drone Signal Detection"
    )
    
    # Save detections
    json_path = config.RESULT_DIR / 'detections_demo.json'
    detector.save_detections(detections, json_path)


if __name__ == '__main__':
    demo_detection()