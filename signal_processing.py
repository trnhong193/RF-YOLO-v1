import numpy as np
import torch
from scipy import signal
from scipy.fft import fft, fftshift, fftfreq
import matplotlib.pyplot as plt
from config import Config

class SignalProcessor:
    """
    Xử lý tín hiệu IQ thành spectrogram cho YOLO detection
    """
    
    def __init__(self, config=None):
        self.config = config or Config()
        
    def iq_to_spectrogram(self, iq_samples, sample_rate=None, normalize=True):
        """
        Chuyển đổi tín hiệu IQ thành spectrogram
        
        Args:
            iq_samples: Complex IQ samples (numpy array hoặc torch tensor)
            sample_rate: Tần số lấy mẫu (Hz)
            normalize: Chuẩn hóa spectrogram về [0, 1]
            
        Returns:
            spectrogram: Numpy array shape (freq_bins, time_steps)
        """
        if isinstance(iq_samples, torch.Tensor):
            iq_samples = iq_samples.cpu().numpy()
        
        # Đảm bảo dữ liệu là complex
        if not np.iscomplexobj(iq_samples):
            # Giả sử I và Q xen kẽ hoặc phân tách
            if len(iq_samples.shape) == 2 and iq_samples.shape[1] == 2:
                iq_samples = iq_samples[:, 0] + 1j * iq_samples[:, 1]
            else:
                raise ValueError("IQ samples must be complex or have shape (N, 2)")
        
        # Tính STFT
        f, t, Zxx = signal.stft(
            iq_samples,
            fs=sample_rate or self.config.FFT_SIZE,
            window=self.config.WINDOW,
            nperseg=self.config.FFT_SIZE,
            noverlap=self.config.FFT_SIZE - self.config.HOP_LENGTH,
            nfft=self.config.FFT_SIZE,
            return_onesided=False
        )
        
        # Tính magnitude spectrogram (dB)
        spectrogram = np.abs(Zxx)
        spectrogram = 20 * np.log10(spectrogram + 1e-10)  # Convert to dB
        
        # Shift zero frequency to center
        spectrogram = np.fft.fftshift(spectrogram, axes=0)
        
        # Resize về kích thước mong muốn
        spectrogram = self._resize_spectrogram(
            spectrogram, 
            target_shape=self.config.INPUT_SIZE
        )
        
        # Normalize
        if normalize:
            spectrogram = self._normalize_spectrogram(spectrogram)
        
        return spectrogram
    
    def _resize_spectrogram(self, spectrogram, target_shape):
        """
        Resize spectrogram về kích thước mục tiêu
        """
        from scipy.ndimage import zoom
        
        current_shape = spectrogram.shape
        zoom_factors = (
            target_shape[0] / current_shape[0],
            target_shape[1] / current_shape[1]
        )
        
        resized = zoom(spectrogram, zoom_factors, order=1)
        return resized
    
    def _normalize_spectrogram(self, spectrogram):
        """
        Chuẩn hóa spectrogram về [0, 1]
        """
        spec_min = spectrogram.min()
        spec_max = spectrogram.max()
        
        if spec_max - spec_min > 0:
            normalized = (spectrogram - spec_min) / (spec_max - spec_min)
        else:
            normalized = np.zeros_like(spectrogram)
        
        return normalized
    
    def add_awgn_noise(self, iq_samples, snr_db):
        """
        Thêm nhiễu AWGN vào tín hiệu IQ
        
        Args:
            iq_samples: Complex IQ samples
            snr_db: SNR mong muốn (dB)
            
        Returns:
            noisy_samples: IQ samples với nhiễu
        """
        if isinstance(iq_samples, torch.Tensor):
            iq_samples = iq_samples.cpu().numpy()
        
        # Tính công suất tín hiệu
        signal_power = np.mean(np.abs(iq_samples) ** 2)
        
        # Tính công suất nhiễu cần thiết
        snr_linear = 10 ** (snr_db / 10)
        noise_power = signal_power / snr_linear
        
        # Tạo nhiễu phức (Gaussian cho cả I và Q)
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(len(iq_samples)) + 
            1j * np.random.randn(len(iq_samples))
        )
        
        noisy_samples = iq_samples + noise
        return noisy_samples
    
    def extract_signal_features(self, spectrogram, bbox, sample_rate=None):
        """
        Trích xuất đặc trưng tín hiệu từ bounding box
        
        Args:
            spectrogram: Spectrogram array
            bbox: Bounding box (x, y, w, h) normalized [0, 1]
            sample_rate: Tần số lấy mẫu
            
        Returns:
            features: Dictionary chứa các đặc trưng
        """
        if sample_rate is None:
            sample_rate = self.config.FFT_SIZE
        
        freq_bins, time_steps = spectrogram.shape
        
        # Chuyển đổi bbox từ normalized sang pixel coordinates
        x_center = int(bbox[0] * time_steps)
        y_center = int(bbox[1] * freq_bins)
        width = int(bbox[2] * time_steps)
        height = int(bbox[3] * freq_bins)
        
        # Tính toán vùng ROI
        x1 = max(0, x_center - width // 2)
        x2 = min(time_steps, x_center + width // 2)
        y1 = max(0, y_center - height // 2)
        y2 = min(freq_bins, y_center + height // 2)
        
        roi = spectrogram[y1:y2, x1:x2]
        
        # Tính các đặc trưng
        features = {}
        
        # Time of Arrival (TOA) - thời điểm bắt đầu
        features['toa'] = x1 / time_steps
        
        # Time of Departure (TOD) - thời điểm kết thúc  
        features['tod'] = x2 / time_steps
        
        # Center Frequency (FC)
        fc_normalized = y_center / freq_bins - 0.5  # [-0.5, 0.5]
        features['fc'] = fc_normalized * sample_rate
        
        # Bandwidth (BW)
        features['bw'] = (height / freq_bins) * sample_rate
        
        # Signal Power
        features['power'] = np.mean(roi)
        
        # Estimate SNR (simplified)
        signal_region = roi
        # Lấy noise từ vùng ngoài signal
        noise_region = np.concatenate([
            spectrogram[:y1, :],
            spectrogram[y2:, :],
            spectrogram[y1:y2, :x1],
            spectrogram[y1:y2, x2:]
        ])
        
        if noise_region.size > 0:
            noise_power = np.mean(noise_region)
            signal_power = np.mean(signal_region)
            features['snr'] = 10 * np.log10(signal_power / (noise_power + 1e-10))
        else:
            features['snr'] = 0.0
        
        # Dwell time (thời gian tồn tại)
        features['dwell_time'] = (x2 - x1) / time_steps
        
        return features
    
    def visualize_spectrogram(self, spectrogram, title="Spectrogram", 
                             bboxes=None, labels=None, save_path=None):
        """
        Hiển thị spectrogram với bounding boxes
        
        Args:
            spectrogram: Spectrogram array
            title: Tiêu đề
            bboxes: List of bounding boxes [(x, y, w, h), ...]
            labels: List of labels tương ứng
            save_path: Đường dẫn lưu hình
        """
        plt.figure(figsize=(12, 6))
        plt.imshow(spectrogram, aspect='auto', origin='lower', 
                   cmap='viridis', interpolation='nearest')
        plt.colorbar(label='Magnitude (dB)')
        plt.xlabel('Time Steps')
        plt.ylabel('Frequency Bins')
        plt.title(title)
        
        # Vẽ bounding boxes nếu có
        if bboxes is not None:
            from matplotlib.patches import Rectangle
            ax = plt.gca()
            
            for idx, bbox in enumerate(bboxes):
                x, y, w, h = bbox
                freq_bins, time_steps = spectrogram.shape
                
                # Convert normalized coordinates to pixel
                x_pixel = x * time_steps
                y_pixel = y * freq_bins
                w_pixel = w * time_steps
                h_pixel = h * freq_bins
                
                # Tạo rectangle (bottom-left corner)
                rect = Rectangle(
                    (x_pixel - w_pixel/2, y_pixel - h_pixel/2),
                    w_pixel, h_pixel,
                    linewidth=2, edgecolor='r', facecolor='none'
                )
                ax.add_patch(rect)
                
                # Thêm label nếu có
                if labels is not None and idx < len(labels):
                    ax.text(x_pixel - w_pixel/2, y_pixel + h_pixel/2 + 5,
                           labels[idx], color='red', fontsize=10,
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()


class MultiSignalGenerator:
    """
    Tạo spectrogram với nhiều tín hiệu đồng thời
    (Mô phỏng môi trường thực tế)
    """
    
    def __init__(self, config=None):
        self.config = config or Config()
        self.signal_processor = SignalProcessor(config)
    
    def generate_multi_signal_iq(self, signal_list, sample_rate, duration):
        """
        Tạo tín hiệu IQ chứa nhiều signal đồng thời
        
        Args:
            signal_list: List of dictionaries containing signal parameters
                [{'type': 'drone', 'fc': 2.45e9, 'bw': 20e6, 'power': 1.0, ...}, ...]
            sample_rate: Sampling rate
            duration: Duration in seconds
            
        Returns:
            combined_iq: Combined IQ samples
            annotations: Ground truth annotations
        """
        num_samples = int(sample_rate * duration)
        combined_iq = np.zeros(num_samples, dtype=np.complex64)
        annotations = []
        
        for sig_params in signal_list:
            # Tạo tín hiệu cho mỗi signal
            sig_iq = self._generate_single_signal(
                sig_params, sample_rate, num_samples
            )
            
            # Cộng vào tín hiệu tổng hợp
            combined_iq += sig_iq
            
            # Lưu annotation
            annotations.append(sig_params)
        
        return combined_iq, annotations
    
    def _generate_single_signal(self, params, sample_rate, num_samples):
        """
        Tạo một tín hiệu đơn lẻ
        """
        signal_type = params.get('type', 'drone')
        fc = params.get('fc', 0)  # Center frequency offset
        bw = params.get('bw', sample_rate / 10)
        power = params.get('power', 1.0)
        modulation = params.get('modulation', 'dsss')
        
        # Tạo tín hiệu baseband
        if modulation == 'dsss':
            sig = self._generate_dsss_signal(num_samples, bw, sample_rate)
        elif modulation == 'fhss':
            sig = self._generate_fhss_signal(num_samples, bw, sample_rate)
        else:
            # Default: random signal
            sig = np.random.randn(num_samples) + 1j * np.random.randn(num_samples)
        
        # Frequency shift
        t = np.arange(num_samples) / sample_rate
        sig = sig * np.exp(2j * np.pi * fc * t)
        
        # Scale by power
        sig = sig * np.sqrt(power)
        
        return sig
    
    def _generate_dsss_signal(self, num_samples, bw, sample_rate):
        """Tạo tín hiệu DSSS đơn giản"""
        # Simplified DSSS signal generation
        chip_rate = max(bw, sample_rate / 1000)  # Ensure chip_rate > 0
        samples_per_chip = max(int(sample_rate / chip_rate), 1)  # Ensure at least 1 sample per chip
        
        num_chips = max(num_samples // samples_per_chip, 1)
        chips = np.random.choice([-1, 1], size=num_chips)
        
        # Repeat each chip
        sig = np.repeat(chips, samples_per_chip)
        
        # Ensure exact length
        if len(sig) < num_samples:
            sig = np.pad(sig, (0, num_samples - len(sig)), mode='constant')
        sig = sig[:num_samples]
        
        # Add I/Q components
        sig = sig + 1j * np.random.randn(num_samples) * 0.1
        
        return sig
    
    def _generate_fhss_signal(self, num_samples, bw, sample_rate):
        """Tạo tín hiệu FHSS đơn giản"""
        # Simplified FHSS signal generation
        hop_duration = 0.01  # 10ms per hop
        samples_per_hop = max(int(sample_rate * hop_duration), 1)  # Ensure at least 1 sample
        
        num_hops = max(num_samples // samples_per_hop, 1)
        sig = np.zeros(num_samples, dtype=np.complex64)
        
        for i in range(num_hops):
            start_idx = i * samples_per_hop
            end_idx = min(start_idx + samples_per_hop, num_samples)
            
            # Random frequency for this hop
            hop_freq = np.random.uniform(-sample_rate/4, sample_rate/4)
            t = np.arange(end_idx - start_idx) / sample_rate
            
            hop_sig = np.exp(2j * np.pi * hop_freq * t)
            sig[start_idx:end_idx] = hop_sig
        
        return sig