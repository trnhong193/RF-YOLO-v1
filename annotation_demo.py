"""
Script demo để hiểu cách sử dụng annotation từ raw_iq/spectrogram
"""

import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

from config import Config
from signal_processing import SignalProcessor


class AnnotationDemo:
    """
    Minh họa cách sử dụng annotation
    """
    
    def __init__(self, data_root='./data'):
        self.data_root = Path(data_root)
        self.config = Config()
        self.signal_processor = SignalProcessor(self.config)
    
    def load_sample(self, band, split, sample_idx):
        """
        Load một mẫu dữ liệu hoàn chỉnh
        
        Returns:
            iq_data: Complex IQ samples
            spectrogram: Ảnh spectrogram
            annotation: JSON annotation
        """
        sample_id = f"{split}_{band}_{sample_idx:05d}"
        
        # Load IQ data
        iq_path = self.data_root / 'raw_iq' / band / split / f"{sample_id}.npy"
        iq_data = np.load(iq_path)
        
        # Load spectrogram
        spec_path = self.data_root / 'spectrograms' / band / split / f"{sample_id}.npy"
        spectrogram = np.load(spec_path)
        
        # Load annotation
        anno_path = self.data_root / 'annotations' / band / split / f"{sample_id}.json"
        with open(anno_path, 'r') as f:
            annotation = json.load(f)
        
        return iq_data, spectrogram, annotation
    
    def print_annotation_info(self, annotation):
        """
        In thông tin annotation một cách dễ hiểu
        """
        print("\n" + "="*80)
        print(f"📋 ANNOTATION THÔNG TIN")
        print("="*80)
        
        # Thông tin chung
        print(f"\n📌 Thông Tin Mẫu:")
        print(f"  Sample ID: {annotation['sample_id']}")
        print(f"  Băng tần: {annotation['band']}")
        print(f"  Split: {annotation['split']}")
        print(f"  Thời gian lấy mẫu: {annotation['duration']*1000:.1f} ms")
        print(f"  Tần số lấy mẫu: {annotation['sample_rate']/1e6:.0f} MHz")
        print(f"  Số lượng tín hiệu: {annotation['num_signals']}")
        
        # Thông tin tín hiệu
        print(f"\n📡 Thông Tin Tín Hiệu:")
        for i, signal in enumerate(annotation['signals'], 1):
            print(f"\n  Signal {i}:")
            print(f"    Loại: {signal['class']:20s} ({signal['type']})")
            print(f"    Modulation: {signal['modulation']}")
            print(f"    Tần số offset: {signal['fc']/1e6:8.2f} MHz (từ {signal['center_freq']/1e9:.1f} GHz)")
            print(f"    Băng thông: {signal['bw']/1e6:8.2f} MHz")
            print(f"    Công suất: {signal['power']:8.4f} (normalized)")
            print(f"    Bắt đầu: {signal['start_time']*1000:8.2f} ms")
            print(f"    Thời gian tồn tại: {signal['duration']*1000:8.2f} ms")
            print(f"    SNR: {signal['snr_db']:8.2f} dB (tín hiệu/nhiễu)")
    
    def create_yolo_annotations(self, annotation):
        """
        Chuyển đổi annotation thành YOLO format
        
        Returns:
            List of YOLO annotations (normalized coordinates)
        """
        yolo_annos = []
        
        sample_rate = annotation['sample_rate']
        duration = annotation['duration']
        
        for signal in annotation['signals']:
            class_name = signal['class']
            class_id = self.config.CLASS_TO_IDX.get(class_name, 0)
            
            # ===== TIME AXIS (horizontal) =====
            # Normalize thời gian bắt đầu
            start_time_norm = signal['start_time'] / duration
            
            # Width = signal duration normalized
            signal_duration_norm = signal['duration'] / duration
            
            # Center time = start + half duration
            x_center = (signal['start_time'] + signal['duration']/2) / duration
            width = signal_duration_norm
            
            # ===== FREQUENCY AXIS (vertical) =====
            center_freq = signal['center_freq']
            fc_offset = signal['fc']
            bw = signal['bw']
            
            # Normalize frequency to [0, 1]
            # Giả sử frequency range = [-bandwidth/2, +bandwidth/2] từ center_freq
            freq_normalized = (fc_offset + center_freq/2) / center_freq
            
            # Height = bandwidth normalized
            height = bw / center_freq
            
            # Clamp to valid range
            x_center = np.clip(x_center, 0.01, 0.99)
            y_center = np.clip(freq_normalized, 0.01, 0.99)
            width = np.clip(width, 0.01, 0.99)
            height = np.clip(height, 0.01, 0.99)
            
            yolo_annos.append({
                'class_id': class_id,
                'class_name': class_name,
                'x_center': x_center,
                'y_center': y_center,
                'width': width,
                'height': height,
                'snr_db': signal['snr_db'],
                'modulation': signal['modulation']
            })
        
        return yolo_annos
    
    def print_yolo_format(self, yolo_annos):
        """
        In annotation dưới dạng YOLO format
        """
        print("\n" + "="*80)
        print(f"🎯 YOLO FORMAT (cho training)")
        print("="*80)
        print(f"\nFormat: <class_id> <x_center> <y_center> <width> <height>")
        print(f"        (tất cả normalized [0-1])\n")
        
        for i, anno in enumerate(yolo_annos, 1):
            print(f"Signal {i}: {anno['class_name']:20s}")
            print(f"  Class ID: {anno['class_id']}")
            print(f"  Bounding Box: {anno['x_center']:.4f} {anno['y_center']:.4f} {anno['width']:.4f} {anno['height']:.4f}")
            print(f"  Position (pixel, 256x256 image):")
            print(f"    Center: ({anno['x_center']*256:.1f}, {anno['y_center']*256:.1f})")
            print(f"    Size: ({anno['width']*256:.1f} × {anno['height']*256:.1f})")
            print(f"  SNR: {anno['snr_db']:.2f} dB")
            print()
    
    def visualize_sample(self, band='2.4GHz', split='train', sample_idx=0, save_path=None):
        """
        Vẽ spectrogram với bounding boxes
        """
        # Load dữ liệu
        iq_data, spectrogram, annotation = self.load_sample(band, split, sample_idx)
        
        # Tạo YOLO annotations
        yolo_annos = self.create_yolo_annotations(annotation)
        
        # Vẽ
        fig, axes = plt.subplots(1, 1, figsize=(12, 6))
        
        # Vẽ spectrogram
        im = axes.imshow(spectrogram, aspect='auto', origin='lower',
                         cmap='viridis', interpolation='nearest')
        plt.colorbar(im, ax=axes, label='Magnitude (normalized)')
        
        # Vẽ bounding boxes
        for anno in yolo_annos:
            # Convert normalized to pixel coordinates
            height_px, width_px = spectrogram.shape
            
            x_pixel = anno['x_center'] * width_px
            y_pixel = anno['y_center'] * height_px
            w_pixel = anno['width'] * width_px
            h_pixel = anno['height'] * height_px
            
            # Vẽ rectangle
            rect = Rectangle(
                (x_pixel - w_pixel/2, y_pixel - h_pixel/2),
                w_pixel, h_pixel,
                linewidth=2, edgecolor='red', facecolor='none',
                label=anno['class_name']
            )
            axes.add_patch(rect)
            
            # Thêm label
            axes.text(x_pixel - w_pixel/2, y_pixel + h_pixel/2 + 10,
                     f"{anno['class_name']}\n({anno['snr_db']:.1f}dB)",
                     color='red', fontsize=9,
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        axes.set_xlabel('Time Steps')
        axes.set_ylabel('Frequency Bins')
        axes.set_title(f"Spectrogram: {band} {split} sample {sample_idx}")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Lưu hình vào: {save_path}")
        
        plt.show()
        
        return iq_data, spectrogram, annotation, yolo_annos
    
    def export_yolo_labels(self, band='2.4GHz', split='train', output_dir=None):
        """
        Xuất tất cả labels dưới dạng YOLO format
        """
        if output_dir is None:
            output_dir = Path(f"./data/yolo_labels/{band}/{split}")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load danh sách samples
        samples_file = self.data_root / f'samples_{band}_{split}.json'
        with open(samples_file, 'r') as f:
            samples = json.load(f)
        
        print(f"\n📤 Xuất YOLO labels cho {band} {split}")
        print(f"   Output: {output_dir}\n")
        
        for sample_info in samples:
            sample_id = sample_info['sample_id']
            
            # Load annotation
            anno_path = self.data_root / 'annotations' / band / split / f"{sample_id}.json"
            with open(anno_path, 'r') as f:
                annotation = json.load(f)
            
            # Create YOLO format
            yolo_annos = self.create_yolo_annotations(annotation)
            
            # Export to text file
            label_path = output_dir / f"{sample_id}.txt"
            with open(label_path, 'w') as f:
                for anno in yolo_annos:
                    f.write(f"{anno['class_id']} {anno['x_center']:.6f} {anno['y_center']:.6f} {anno['width']:.6f} {anno['height']:.6f}\n")
        
        print(f"✅ Xuất {len(samples)} labels thành công!")
        return output_dir


def main():
    """
    Demo chính
    """
    print("\n" + "="*80)
    print("DEMO: HIỂU ANNOTATION")
    print("="*80)
    
    # Khởi tạo demo
    demo = AnnotationDemo(data_root='./data')
    
    # Chọn sample
    band = '2.4GHz'
    split = 'train'
    sample_idx = 0
    
    print(f"\n🔍 Loading sample: {band}/{split}/{sample_idx}")
    
    try:
        # Load dữ liệu
        iq_data, spectrogram, annotation = demo.load_sample(band, split, sample_idx)
        
        print(f"✅ Loaded successfully!")
        print(f"   IQ shape: {iq_data.shape}")
        print(f"   Spectrogram shape: {spectrogram.shape}")
        
        # In thông tin annotation
        demo.print_annotation_info(annotation)
        
        # Tạo YOLO format
        yolo_annos = demo.create_yolo_annotations(annotation)
        demo.print_yolo_format(yolo_annos)
        
        # Vẽ visualization
        print(f"\n📊 Vẽ spectrogram với bounding boxes...")
        demo.visualize_sample(band, split, sample_idx, 
                            save_path=f"./results/sample_{band}_{split}_{sample_idx}.png")
        
        # Export YOLO labels
        print(f"\n📤 Xuất toàn bộ YOLO labels...")
        demo.export_yolo_labels(band, split, f"./data/yolo_labels/{band}/{split}")
        
    except FileNotFoundError as e:
        print(f"❌ Lỗi: {e}")
        print(f"\n⚠️  Vui lòng chạy generate_synthetic_data.py trước để tạo dữ liệu!")


if __name__ == '__main__':
    main()
