import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import pickle
from signal_processing import SignalProcessor, MultiSignalGenerator
from config import Config

class DroneSignalDataset(Dataset):
    """
    Dataset cho tín hiệu UAV/Drone
    """
    
    def __init__(self, data_root, mode='train', config=None, 
                 augment=False, band='2.4GHz'):
        """
        Args:
            data_root: Thư mục gốc chứa dữ liệu
            mode: 'train', 'val', hoặc 'test'
            config: Config object
            augment: Có sử dụng data augmentation không
            band: Băng tần ('900MHz', '2.4GHz', '5.8GHz')
        """
        self.data_root = Path(data_root)
        self.mode = mode
        self.config = config or Config()
        self.augment = augment and (mode == 'train')
        self.band = band
        
        self.signal_processor = SignalProcessor(config)
        self.band_config = self.config.get_band_config(band)
        
        # Load danh sách samples
        self.samples = self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples for {mode} mode in {band} band")
    
    def _load_samples(self):
        """Load danh sách các samples"""
        sample_list_file = self.data_root / f'{self.mode}_{self.band}.json'
        
        if sample_list_file.exists():
            with open(sample_list_file, 'r') as f:
                samples = json.load(f)
        else:
            # Tự động tạo danh sách samples từ thư mục
            samples = self._create_sample_list()
            
            # Lưu lại
            with open(sample_list_file, 'w') as f:
                json.dump(samples, f, indent=2)
        
        return samples
    
    def _create_sample_list(self):
        """Tạo danh sách samples từ thư mục dữ liệu"""
        samples = []
        
        data_dir = self.data_root / 'raw_iq' / self.band / self.mode
        annotation_dir = self.data_root / 'annotations' / self.band / self.mode
        
        if not data_dir.exists():
            print(f"Warning: Data directory {data_dir} does not exist")
            return samples
        
        # Duyệt qua các file IQ
        for iq_file in data_dir.glob('*.npy'):
            # Tìm file annotation tương ứng
            annotation_file = annotation_dir / f'{iq_file.stem}.json'
            
            if annotation_file.exists():
                samples.append({
                    'iq_path': str(iq_file),
                    'annotation_path': str(annotation_file),
                    'sample_id': iq_file.stem
                })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Returns:
            spectrogram: Tensor shape (1, H, W)
            target: Dictionary chứa thông tin ground truth
        """
        sample_info = self.samples[idx]
        
        # Load IQ samples
        iq_samples = np.load(sample_info['iq_path'])
        
        # Load annotations
        with open(sample_info['annotation_path'], 'r') as f:
            annotations = json.load(f)
        
        # Apply augmentation nếu cần
        if self.augment:
            iq_samples = self._augment_signal(iq_samples)
        
        # Convert IQ to spectrogram
        spectrogram = self.signal_processor.iq_to_spectrogram(
            iq_samples,
            sample_rate=self.band_config['sample_rate'],
            normalize=True
        )
        
        # Convert to tensor
        spectrogram = torch.FloatTensor(spectrogram).unsqueeze(0)  # (1, H, W)
        
        # Prepare target
        target = self._prepare_target(annotations, spectrogram.shape)
        
        return spectrogram, target
    
    def _augment_signal(self, iq_samples):
        """Apply data augmentation"""
        aug_config = self.config.AUGMENTATION
        
        # Random SNR
        if np.random.rand() < 0.5:
            snr_db = np.random.uniform(*aug_config['snr_range'])
            iq_samples = self.signal_processor.add_awgn_noise(iq_samples, snr_db)
        
        # Random frequency shift
        if np.random.rand() < 0.3:
            shift = np.random.uniform(*aug_config['freq_shift_range'])
            t = np.arange(len(iq_samples)) / self.band_config['sample_rate']
            freq_shift = shift * self.band_config['bandwidth']
            iq_samples = iq_samples * np.exp(2j * np.pi * freq_shift * t)
        
        # Random amplitude scaling
        if np.random.rand() < 0.3:
            scale = np.random.uniform(*aug_config['scaling_range'])
            iq_samples = iq_samples * scale
        
        return iq_samples
    
    def _prepare_target(self, annotations, spec_shape):
        """
        Chuẩn bị target theo định dạng YOLO
        
        Target format:
        - boxes: Bounding boxes (N, 4) [x_center, y_center, width, height] normalized
        - labels: Class labels (N,)
        - grid_targets: Grid-based targets (S, S, B*5 + C)
        """
        _, H, W = spec_shape
        S = self.config.GRID_SIZE
        B = self.config.NUM_BOXES
        C = self.config.NUM_CLASSES
        
        boxes = []
        labels = []
        
        for ann in annotations['objects']:
            # Bounding box (đã normalized trong annotation)
            bbox = [
                ann['bbox']['x_center'],
                ann['bbox']['y_center'],
                ann['bbox']['width'],
                ann['bbox']['height']
            ]
            boxes.append(bbox)
            
            # Label
            class_name = ann['class']
            label = self.config.CLASS_TO_IDX.get(class_name, 0)
            labels.append(label)
        
        # Convert to tensors
        if len(boxes) > 0:
            boxes = torch.FloatTensor(boxes)
            labels = torch.LongTensor(labels)
        else:
            boxes = torch.zeros((0, 4))
            labels = torch.zeros((0,), dtype=torch.long)
        
        # Create grid-based targets
        grid_targets = self._create_grid_targets(boxes, labels, S, B, C)
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'grid_targets': grid_targets,
            'num_objects': len(boxes)
        }
        
        return target
    
    def _create_grid_targets(self, boxes, labels, S, B, C):
        """
        Tạo target theo grid-based format cho YOLO
        
        Returns:
            grid_targets: Tensor shape (S, S, B*5 + C)
        """
        grid_targets = torch.zeros(S, S, B * 5 + C)
        
        for box, label in zip(boxes, labels):
            x_center, y_center, width, height = box
            
            # Xác định grid cell chứa object
            i = int(x_center * S)  # Column
            j = int(y_center * S)  # Row
            
            # Clamp to valid range
            i = min(max(i, 0), S - 1)
            j = min(max(j, 0), S - 1)
            
            # Tọa độ tương đối trong grid cell
            x_cell = x_center * S - i
            y_cell = y_center * S - j
            
            # Set target cho grid cell này
            # Format: [confidence, x, y, w, h] * B + [class_probs] * C
            
            # Chỉ set cho box đầu tiên (có thể mở rộng cho nhiều boxes)
            grid_targets[j, i, 0] = 1.0  # Confidence
            grid_targets[j, i, 1] = x_cell
   
            grid_targets[j, i, 2] = y_cell
            grid_targets[j, i, 3] = width
            grid_targets[j, i, 4] = height
            
            # Class probabilities (one-hot encoding)
            class_offset = B * 5
            grid_targets[j, i, class_offset + label] = 1.0
        
        return grid_targets


class SyntheticDroneDataset(Dataset):
    """
    Dataset tổng hợp để tạo dữ liệu huấn luyện khi chưa có dữ liệu thực
    """
    
    def __init__(self, num_samples=1000, mode='train', config=None, band='2.4GHz'):
        self.num_samples = num_samples
        self.mode = mode
        self.config = config or Config()
        self.band = band
        
        self.signal_processor = SignalProcessor(config)
        self.multi_signal_gen = MultiSignalGenerator(config)
        self.band_config = self.config.get_band_config(band)
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        """Tạo một sample tổng hợp"""
        # Random số lượng signals (1-7 signals)
        num_signals = np.random.randint(1, 8)
        
        # Tạo signal parameters
        signal_list = []
        annotations = []
        
        sample_rate = self.band_config['sample_rate']
        bandwidth = self.band_config['bandwidth']
        duration = 0.1  # 100ms
        
        for _ in range(num_signals):
            # Random class (ưu tiên drone classes)
            if np.random.rand() < 0.7:  # 70% là drone
                drone_classes = [c for c in self.config.DRONE_CLASSES 
                               if c.startswith('DJI')]
                class_name = np.random.choice(drone_classes)
            else:
                class_name = np.random.choice(['WiFi', 'Bluetooth', 'Other_Interference'])
            
            # Random signal parameters
            sig_bw = np.random.uniform(5e6, 40e6)  # 5-40 MHz
            fc_offset = np.random.uniform(-bandwidth/3, bandwidth/3)
            power = np.random.uniform(0.5, 2.0)
            
            modulation = 'dsss' if 'DJI' in class_name else 'fhss'
            
            signal_params = {
                'type': class_name,
                'fc': fc_offset,
                'bw': sig_bw,
                'power': power,
                'modulation': modulation,
                'class': class_name
            }
            
            signal_list.append(signal_params)
        
        # Generate combined IQ signal
        combined_iq, _ = self.multi_signal_gen.generate_multi_signal_iq(
            signal_list, sample_rate, duration
        )
        
        # Add noise
        snr_db = np.random.uniform(-10, 20)
        combined_iq = self.signal_processor.add_awgn_noise(combined_iq, snr_db)
        
        # Convert to spectrogram
        spectrogram = self.signal_processor.iq_to_spectrogram(
            combined_iq,
            sample_rate=sample_rate,
            normalize=True
        )
        
        # Create synthetic annotations (simplified)
        boxes, labels = self._create_synthetic_annotations(
            signal_list, spectrogram.shape
        )
        
        # Convert to tensor
        spectrogram = torch.FloatTensor(spectrogram).unsqueeze(0)
        
        # Prepare target
        target = self._prepare_target(boxes, labels)
        
        return spectrogram, target
    
    def _create_synthetic_annotations(self, signal_list, spec_shape):
        """Tạo annotations tổng hợp cho các signals"""
        H, W = spec_shape
        boxes = []
        labels = []
        
        # Chia không gian time-frequency
        time_slots = np.linspace(0, 1, len(signal_list) + 1)
        
        for idx, sig_params in enumerate(signal_list):
            # Time position
            t_start = time_slots[idx]
            t_end = time_slots[idx + 1]
            t_center = (t_start + t_end) / 2
            t_width = t_end - t_start
            
            # Frequency position (based on fc offset)
            fc_offset = sig_params['fc']
            bw = sig_params['bw']
            sample_rate = self.band_config['sample_rate']
            
            f_center = 0.5 + (fc_offset / sample_rate)  # Normalized
            f_width = bw / sample_rate
            
            # Clamp to valid range
            f_center = np.clip(f_center, 0, 1)
            f_width = np.clip(f_width, 0.05, 0.3)
            
            bbox = [t_center, f_center, t_width, f_width]
            boxes.append(bbox)
            
            class_name = sig_params['class']
            label = self.config.CLASS_TO_IDX.get(class_name, 0)
            labels.append(label)
        
        return boxes, labels
    
    def _prepare_target(self, boxes, labels):
        """Chuẩn bị target"""
        S = self.config.GRID_SIZE
        B = self.config.NUM_BOXES
        C = self.config.NUM_CLASSES
        
        boxes = torch.FloatTensor(boxes)
        labels = torch.LongTensor(labels)
        
        # Create grid targets
        grid_targets = torch.zeros(S, S, B * 5 + C)
        
        for box, label in zip(boxes, labels):
            x_center, y_center, width, height = box
            
            i = int(x_center * S)
            j = int(y_center * S)
            
            i = min(max(i, 0), S - 1)
            j = min(max(j, 0), S - 1)
            
            x_cell = x_center * S - i
            y_cell = y_center * S - j
            
            grid_targets[j, i, 0] = 1.0
            grid_targets[j, i, 1] = x_cell
            grid_targets[j, i, 2] = y_cell
            grid_targets[j, i, 3] = width
            grid_targets[j, i, 4] = height
            
            class_offset = B * 5
            grid_targets[j, i, class_offset + label] = 1.0
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'grid_targets': grid_targets,
            'num_objects': len(boxes)
        }
        
        return target


def create_dataloaders(config, batch_size=None, use_synthetic=False):
    """
    Tạo DataLoaders cho train, validation và test
    
    Args:
        config: Config object
        batch_size: Batch size (None để dùng từ config)
        use_synthetic: Sử dụng synthetic data hay real data
        
    Returns:
        train_loader, val_loader, test_loader
    """
    batch_size = batch_size or config.BATCH_SIZE
    
    if use_synthetic:
        print("Using synthetic dataset...")
        train_dataset = SyntheticDroneDataset(
            num_samples=5000, mode='train', config=config
        )
        val_dataset = SyntheticDroneDataset(
            num_samples=1000, mode='val', config=config
        )
        test_dataset = SyntheticDroneDataset(
            num_samples=1000, mode='test', config=config
        )
    else:
        print("Using real dataset...")
        train_dataset = DroneSignalDataset(
            config.DATA_ROOT, mode='train', config=config, augment=True
        )
        val_dataset = DroneSignalDataset(
            config.DATA_ROOT, mode='val', config=config, augment=False
        )
        test_dataset = DroneSignalDataset(
            config.DATA_ROOT, mode='test', config=config, augment=False
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def collate_fn(batch):
    """
    Custom collate function để xử lý batch với số lượng objects khác nhau
    """
    spectrograms = []
    targets = []
    
    for spec, target in batch:
        spectrograms.append(spec)
        targets.append(target)
    
    spectrograms = torch.stack(spectrograms, dim=0)
    
    return spectrograms, targets