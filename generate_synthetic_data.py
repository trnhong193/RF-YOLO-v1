"""
Script để tạo dữ liệu synthetic cho training
Tạo tín hiệu IQ, spectrogram và annotations cho các drone tại các băng tần khác nhau
"""

import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime
import logging
from tqdm import tqdm
import gc

from config import Config
from signal_processing import SignalProcessor, MultiSignalGenerator
from setup_data_folders import DataFolderSetup


class SyntheticDataGenerator:
    """
    Tạo dữ liệu synthetic cho training
    """
    
    def __init__(self, data_root='./data', config=None):
        """
        Khởi tạo SyntheticDataGenerator
        
        Args:
            data_root (str): Thư mục gốc để lưu dữ liệu
            config: Config object
        """
        self.data_root = Path(data_root)
        self.config = config or Config()
        self.signal_processor = SignalProcessor(config)
        self.multi_gen = MultiSignalGenerator(config)
        
        # Setup logging
        self._setup_logging()
        
        # Cấu hình tạo dữ liệu
        self.duration = 0.05  # 50ms per sample (reduced from 100ms for faster generation)
        self.num_signals_per_sample = (1, 3)  # 1-3 signals per sample
        self.snr_range = (-20, 10)  # dB
        
    def _setup_logging(self):
        """Thiết lập logging"""
        log_dir = self.data_root.parent / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = log_dir / f'synthetic_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def generate_all_synthetic_data(self, num_samples_per_split=100):
        """
        Tạo dữ liệu synthetic cho toàn bộ các băng tần
        
        Args:
            num_samples_per_split (int): Số mẫu cho mỗi split (train/val/test)
        """
        self.logger.info("=" * 80)
        self.logger.info("BẮT ĐẦU TẠO DỮ LIỆU SYNTHETIC")
        self.logger.info("=" * 80)
        
        # Đảm bảo folder được tạo
        setup = DataFolderSetup(str(self.data_root))
        setup.create_folders()
        
        for band, band_config in self.config.FREQ_BANDS.items():
            self.logger.info(f"\n📡 Đang xử lý băng tần: {band}")
            self.logger.info(f"   Tần số trung tâm: {band_config['center_freq']/1e9:.2f} GHz")
            self.logger.info(f"   Băng thông: {band_config['bandwidth']/1e6:.0f} MHz")
            self.logger.info(f"   Sample rate: {band_config['sample_rate']/1e6:.0f} MHz")
            
            # Tạo dữ liệu cho mỗi split
            for split in ['train', 'val', 'test']:
                num_samples = num_samples_per_split if split == 'train' else num_samples_per_split // 2
                self.logger.info(f"\n  📊 Split: {split} ({num_samples} mẫu)")
                self.generate_band_data(band, split, num_samples)
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("✅ HOÀN THÀNH TẠO DỮ LIỆU SYNTHETIC")
        self.logger.info("=" * 80)
    
    def generate_band_data(self, band, split, num_samples):
        """
        Tạo dữ liệu cho một băng tần và split cụ thể
        
        Args:
            band (str): Tên băng tần ('900MHz', '2.4GHz', '5.8GHz')
            split (str): 'train', 'val', hoặc 'test'
            num_samples (int): Số mẫu cần tạo
        """
        band_config = self.config.get_band_config(band)
        sample_rate = band_config['sample_rate']
        
        # Thư mục lưu dữ liệu
        raw_iq_dir = self.data_root / 'raw_iq' / band / split
        spec_dir = self.data_root / 'spectrograms' / band / split
        anno_dir = self.data_root / 'annotations' / band / split
        
        # Danh sách samples
        samples_list = []
        
        # Tạo tính chất bar
        pbar = tqdm(range(num_samples), desc=f"  Tạo {split:5s}", unit="samples")
        
        for sample_idx in pbar:
            try:
                # Tạo tín hiệu IQ
                iq_data, annotations = self._generate_sample(band_config)
                
                # Chuyển đổi thành spectrogram
                spectrogram = self.signal_processor.iq_to_spectrogram(
                    iq_data, 
                    sample_rate=sample_rate,
                    normalize=True
                )
                
                # Tên file
                filename = f"{split}_{band}_{sample_idx:05d}"
                
                # Lưu IQ samples (dạng .npy - nhanh hơn, nhẹ hơn pkl)
                iq_path = raw_iq_dir / f"{filename}.npy"
                np.save(iq_path, iq_data)
                
                # Lưu spectrogram
                spec_path = spec_dir / f"{filename}.npy"
                np.save(spec_path, spectrogram)
                
                # Lưu annotations
                anno_path = anno_dir / f"{filename}.json"
                with open(anno_path, 'w') as f:
                    json.dump({
                        'sample_id': filename,
                        'band': band,
                        'split': split,
                        'signals': annotations,
                        'num_signals': len(annotations),
                        'duration': self.duration,
                        'sample_rate': sample_rate
                    }, f, indent=2)
                
                # Thêm vào danh sách
                samples_list.append({
                    'sample_id': filename,
                    'iq_path': str(iq_path),
                    'spec_path': str(spec_path),
                    'anno_path': str(anno_path),
                    'num_signals': len(annotations),
                    'classes': [s['class'] for s in annotations]
                })
                
            except Exception as e:
                self.logger.warning(f"Lỗi khi tạo sample {sample_idx}: {str(e)}")
                continue
        
        # Lưu danh sách samples
        samples_list_file = self.data_root / f'samples_{band}_{split}.json'
        with open(samples_list_file, 'w') as f:
            json.dump(samples_list, f, indent=2)
        
        self.logger.info(f"    ✓ Tạo {len(samples_list)}/{num_samples} mẫu thành công")
    
    def _generate_sample(self, band_config):
        """
        Tạo một mẫu dữ liệu
        
        Returns:
            iq_data: Complex IQ samples
            annotations: List of signal annotations
        """
        sample_rate = band_config['sample_rate']
        
        # Quyết định số lượng tín hiệu
        num_signals = np.random.randint(
            self.num_signals_per_sample[0],
            self.num_signals_per_sample[1] + 1
        )
        
        # Tạo danh sách tín hiệu
        signal_list = []
        
        for _ in range(num_signals):
            signal_params = self._generate_signal_params(band_config)
            signal_list.append(signal_params)
        
        # Tạo tín hiệu IQ tổng hợp
        iq_data, annotations = self.multi_gen.generate_multi_signal_iq(
            signal_list,
            sample_rate,
            self.duration
        )
        
        # Thêm nhiễu AWGN
        snr_db = np.random.uniform(self.snr_range[0], self.snr_range[1])
        iq_data = self.signal_processor.add_awgn_noise(iq_data, snr_db)
        
        # Thêm SNR vào annotations
        for anno in annotations:
            anno['snr_db'] = snr_db
        
        return iq_data, annotations
    
    def _generate_signal_params(self, band_config):
        """
        Tạo tham số cho một tín hiệu
        
        Returns:
            dict: Tham số tín hiệu
        """
        center_freq = band_config['center_freq']
        bandwidth = band_config['bandwidth']
        sample_rate = band_config['sample_rate']
        
        # Chọn loại signal
        signal_class = np.random.choice(self.config.DRONE_CLASSES)
        
        # Tần số offset từ tần số trung tâm
        max_offset = max(bandwidth / 2 - 5e6, 1e6)  # Giữ signal trong băng tần, tối thiểu 1 MHz
        fc_offset = np.random.uniform(-max_offset, max_offset)
        
        # Băng thông của signal
        # Đảm bảo bw luôn lớn hơn sample_rate / 1000 để tránh division by zero
        min_bw = sample_rate / 1000  # Tối thiểu 0.1% sample rate
        max_bw = min(bandwidth / 2, sample_rate / 10)  # Tối đa 10% sample rate
        
        if signal_class.startswith('DJI'):
            bw = np.random.uniform(max(min_bw, 5e6), max(min_bw + 1e6, 20e6))  # 5-20 MHz
            modulation = 'dsss'
        else:
            bw = np.random.uniform(max(min_bw, 1e6), max(min_bw + 1e6, 10e6))   # 1-10 MHz
            modulation = 'fhss'
        
        # Công suất signal
        power = np.random.uniform(0.1, 1.0)
        
        # Thời gian xuất hiện
        start_time = np.random.uniform(0, self.duration * 0.5)
        duration_signal = np.random.uniform(0.01, self.duration * 0.8)
        
        return {
            'class': signal_class,
            'type': 'drone' if signal_class.startswith('DJI') else 'interference',
            'fc': fc_offset,
            'bw': bw,
            'power': power,
            'modulation': modulation,
            'start_time': start_time,
            'duration': duration_signal,
            'center_freq': center_freq
        }
    
    def verify_synthetic_data(self):
        """
        Kiểm tra dữ liệu synthetic đã tạo
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("KIỂM TRA DỮ LIỆU SYNTHETIC")
        self.logger.info("=" * 80)
        
        total_samples = 0
        total_size = 0
        
        for band in self.config.FREQ_BANDS.keys():
            for split in ['train', 'val', 'test']:
                anno_dir = self.data_root / 'annotations' / band / split
                
                if anno_dir.exists():
                    anno_files = list(anno_dir.glob('*.json'))
                    num_files = len(anno_files)
                    
                    if num_files > 0:
                        # Tính kích thước
                        size_bytes = sum(f.stat().st_size for f in anno_dir.glob('*'))
                        size_mb = size_bytes / (1024 * 1024)
                        
                        total_samples += num_files
                        total_size += size_mb
                        
                        self.logger.info(f"  {band:8s} - {split:5s}: {num_files:4d} mẫu ({size_mb:6.2f} MB)")
        
        self.logger.info("-" * 80)
        self.logger.info(f"Tổng: {total_samples} mẫu, {total_size:.2f} MB")
    
    def get_sample_statistics(self):
        """
        Lấy thống kê về các mẫu đã tạo
        """
        statistics = {
            'by_band': {},
            'by_split': {},
            'by_class': {}
        }
        
        for band in self.config.FREQ_BANDS.keys():
            statistics['by_band'][band] = 0
            
            for split in ['train', 'val', 'test']:
                if split not in statistics['by_split']:
                    statistics['by_split'][split] = 0
                
                anno_dir = self.data_root / 'annotations' / band / split
                
                if anno_dir.exists():
                    anno_files = list(anno_dir.glob('*.json'))
                    statistics['by_band'][band] += len(anno_files)
                    statistics['by_split'][split] += len(anno_files)
        
        return statistics
    
    def generate_optimized(self, num_samples_per_split=100, batch_size=10):
        """
        Tạo dữ liệu optimized với batch processing (tránh ngắt giữa chừng)
        
        Args:
            num_samples_per_split (int): Số mẫu cho mỗi split
            batch_size (int): Số mẫu tạo trước khi clear memory
        """
        import gc
        
        self.logger.info("=" * 80)
        self.logger.info("BẮT ĐẦU TẠO DỮ LIỆU SYNTHETIC (OPTIMIZED)")
        self.logger.info("=" * 80)
        
        # Đảm bảo folder được tạo
        setup = DataFolderSetup(str(self.data_root))
        setup.create_folders()
        
        for band, band_config in self.config.FREQ_BANDS.items():
            self.logger.info(f"\n📡 Đang xử lý băng tần: {band}")
            self.logger.info(f"   Tần số trung tâm: {band_config['center_freq']/1e9:.2f} GHz")
            self.logger.info(f"   Băng thông: {band_config['bandwidth']/1e6:.0f} MHz")
            
            for split in ['train', 'val', 'test']:
                num_samples = num_samples_per_split if split == 'train' else num_samples_per_split // 2
                self.logger.info(f"\n  📊 Split: {split} ({num_samples} mẫu, batch_size={batch_size})")
                
                band_config = self.config.get_band_config(band)
                sample_rate = band_config['sample_rate']
                
                # Thư mục lưu dữ liệu
                raw_iq_dir = self.data_root / 'raw_iq' / band / split
                spec_dir = self.data_root / 'spectrograms' / band / split
                anno_dir = self.data_root / 'annotations' / band / split
                
                samples_list = []
                pbar = tqdm(range(num_samples), desc=f"  Tạo {split:5s}", unit="samples")
                
                for sample_idx in pbar:
                    try:
                        # Tạo tín hiệu IQ
                        iq_data, annotations = self._generate_sample(band_config)
                        
                        # Chuyển đổi thành spectrogram
                        spectrogram = self.signal_processor.iq_to_spectrogram(
                            iq_data, 
                            sample_rate=sample_rate,
                            normalize=True
                        )
                        
                        # Tên file
                        filename = f"{split}_{band}_{sample_idx:05d}"
                        
                        # Lưu dữ liệu
                        iq_path = raw_iq_dir / f"{filename}.npy"
                        spec_path = spec_dir / f"{filename}.npy"
                        anno_path = anno_dir / f"{filename}.json"
                        
                        np.save(iq_path, iq_data)
                        np.save(spec_path, spectrogram)
                        
                        with open(anno_path, 'w') as f:
                            json.dump({
                                'sample_id': filename,
                                'band': band,
                                'split': split,
                                'signals': annotations,
                                'num_signals': len(annotations),
                                'duration': self.duration,
                                'sample_rate': sample_rate
                            }, f, indent=2)
                        
                        samples_list.append({
                            'sample_id': filename,
                            'iq_path': str(iq_path),
                            'spec_path': str(spec_path),
                            'anno_path': str(anno_path),
                            'num_signals': len(annotations),
                            'classes': [s['class'] for s in annotations]
                        })
                        
                        # Clear memory mỗi batch
                        if (sample_idx + 1) % batch_size == 0:
                            gc.collect()
                    
                    except Exception as e:
                        self.logger.warning(f"Lỗi sample {sample_idx}: {str(e)}")
                        continue
                
                # Lưu danh sách samples
                samples_list_file = self.data_root / f'samples_{band}_{split}.json'
                with open(samples_list_file, 'w') as f:
                    json.dump(samples_list, f, indent=2)
                
                self.logger.info(f"    ✓ Tạo {len(samples_list)}/{num_samples} mẫu thành công")
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("✅ HOÀN THÀNH TẠO DỮ LIỆU SYNTHETIC")
        self.logger.info("=" * 80)


def main():
    """
    Hàm chính để tạo dữ liệu synthetic
    """
    print("\n" + "=" * 80)
    print("CÔNG CỤ TẠO DỮ LIỆU SYNTHETIC CHO RF-BASED DRONE DETECTION")
    print("=" * 80 + "\n")
    
    # Khởi tạo generator
    generator = SyntheticDataGenerator(data_root='./data')
    
    # Tạo dữ liệu (phiên bản optimized)
    # Tăng num_samples_per_split theo nhu cầu
    # batch_size: số mẫu tạo trước khi xóa bộ nhớ (tránh ngắt giữa chừng)
    generator.generate_optimized(
        num_samples_per_split=100,  # 100 train, 50 val, 50 test
        batch_size=10               # Clear memory mỗi 10 mẫu
    )
    
    # Kiểm tra dữ liệu
    generator.verify_synthetic_data()
    
    # Lấy thống kê
    stats = generator.get_sample_statistics()
    print("\n📊 THỐNG KÊ:")
    print(f"Theo băng tần: {stats['by_band']}")
    print(f"Theo split: {stats['by_split']}")
    
    return generator


if __name__ == '__main__':
    generator = main()
