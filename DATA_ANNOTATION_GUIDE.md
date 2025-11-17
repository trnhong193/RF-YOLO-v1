# Hướng Dẫn Cấu Trúc Dữ Liệu và Annotation

## 📁 Cấu Trúc Thư Mục Dữ Liệu

```
data/
├── raw_iq/                          # Tín hiệu IQ thô
│   ├── 900MHz/
│   │   ├── train/    ← IQ samples (.npy)
│   │   ├── val/
│   │   └── test/
│   ├── 2.4GHz/
│   └── 5.8GHz/
│
├── spectrograms/                    # Spectrogram (ảnh)
│   ├── 900MHz/
│   │   ├── train/    ← Ảnh spectrogram (.npy)
│   │   ├── val/
│   │   └── test/
│   ├── 2.4GHz/
│   └── 5.8GHz/
│
├── annotations/                     # Metadata của cả raw_iq và spectrogram
│   ├── 900MHz/
│   │   ├── train/    ← JSON chứa thông tin chi tiết
│   │   ├── val/
│   │   └── test/
│   ├── 2.4GHz/
│   └── 5.8GHz/
│
└── samples_*.json                   # Danh sách toàn bộ samples
```

---

## 📋 Ý Nghĩa Các Trường Annotation

### **1. Thông Tin Chung**

```json
{
  "sample_id": "train_2.4GHz_00008",  # ID duy nhất của mẫu
  "band": "2.4GHz",                   # Băng tần (900MHz, 2.4GHz, 5.8GHz)
  "split": "train",                   # Loại: train, val, hay test
  "num_signals": 1,                   # Số lượng tín hiệu trong mẫu
  "duration": 0.05,                   # Thời gian lấy mẫu (giây)
  "sample_rate": 200000000.0          # Tần số lấy mẫu (Hz = 200 MHz)
}
```

### **2. Thông Tin Tín Hiệu (Signal Parameters)**

```json
{
  "class": "DJI_Spark",                              # Loại drone/tín hiệu
  "type": "drone",                                   # drone hoặc interference
  
  "fc": 23997587.619717196,                         # Tần số offset từ tân số trung tâm (Hz)
                                                    # Nếu center_freq = 2.4GHz
                                                    # fc_thực = 2.4e9 + 23997587.62 ≈ 2.424 GHz
  
  "bw": 19147835.985262528,                         # Băng thông tín hiệu (Hz ≈ 19.15 MHz)
  
  "power": 0.9896580737712299,                      # Công suất tương đối [0-1]
                                                    # 0 = yếu, 1 = mạnh
  
  "modulation": "dsss",                             # Kiểu modulation
                                                    # dsss: Direct Sequence Spread Spectrum
                                                    # fhss: Frequency Hopping Spread Spectrum
  
  "start_time": 0.0033981680531103816,              # Thời gian bắt đầu (giây)
                                                    # Signal xuất hiện sau 3.4ms
  
  "duration": 0.021582538663991784,                 # Thời gian tồn tại (giây)
                                                    # Signal tồn tại 21.6ms
  
  "center_freq": 2400000000.0,                      # Tần số trung tâm băng tần (Hz = 2.4 GHz)
  
  "snr_db": -6.099391277117386                      # Tỷ lệ Tín hiệu/Nhiễu (dB)
                                                    # > 0: Tín hiệu mạnh hơn nhiễu
                                                    # < 0: Nhiễu mạnh hơn tín hiệu
                                                    # ~ -6dB: Khó phát hiện
}
```

---

## 🎯 Cách Sử Dụng Annotation cho YOLO Training

### **Bước 1: Load Raw IQ Data**

```python
import numpy as np
import json
from pathlib import Path

# Load tín hiệu IQ
band = "2.4GHz"
split = "train"
sample_id = "train_2.4GHz_00008"

iq_path = Path(f"data/raw_iq/{band}/{split}/{sample_id}.npy")
iq_data = np.load(iq_path)  # Shape: (num_samples,) - Complex64

# Load annotation
anno_path = Path(f"data/annotations/{band}/{split}/{sample_id}.json")
with open(anno_path, 'r') as f:
    annotation = json.load(f)

print(f"IQ Data Shape: {iq_data.shape}")
print(f"Sample Rate: {annotation['sample_rate']} Hz")
print(f"Duration: {annotation['duration']} s")
print(f"Number of Signals: {annotation['num_signals']}")
```

### **Bước 2: Load Spectrogram**

```python
# Load spectrogram (ảnh đã xử lý)
spec_path = Path(f"data/spectrograms/{band}/{split}/{sample_id}.npy")
spectrogram = np.load(spec_path)  # Shape: (256, 256) - float32

print(f"Spectrogram Shape: {spectrogram.shape}")
print(f"Range: [{spectrogram.min():.4f}, {spectrogram.max():.4f}]")
```

### **Bước 3: Chuyển Đổi thành YOLO Format**

```python
def create_yolo_annotations(annotation, spec_shape=(256, 256)):
    """
    Chuyển đổi annotation thành YOLO format
    YOLO format: <class_id> <x_center> <y_center> <width> <height>
    (tất cả normalized [0-1])
    """
    yolo_annotations = []
    
    for signal in annotation['signals']:
        signal_class = signal['class']
        class_id = get_class_id(signal_class)  # Ánh xạ tên → ID
        
        # Tính toán bounding box từ signal parameters
        sample_rate = annotation['sample_rate']
        duration = annotation['duration']
        center_freq = signal['center_freq']
        
        # Time coordinates (từ start_time đến start_time + duration)
        start_time = signal['start_time']
        signal_duration = signal['duration']
        
        # TOA (Time of Arrival) - start time normalized
        toa_normalized = start_time / duration
        
        # Width - signal duration normalized
        width_normalized = signal_duration / duration
        
        # Frequency coordinates
        fc = signal['fc']
        bw = signal['bw']
        
        # Center frequency normalized (-0.5 to 0.5, sau đó shift to 0-1)
        fc_normalized = (fc / (center_freq * 2) + 0.5)
        
        # Height - bandwidth normalized
        bw_normalized = bw / center_freq
        
        # Clamp to [0, 1]
        x_center = np.clip(toa_normalized, 0, 1)
        y_center = np.clip(fc_normalized, 0, 1)
        width = np.clip(width_normalized, 0, 1)
        height = np.clip(bw_normalized, 0, 1)
        
        yolo_annotations.append({
            'class_id': class_id,
            'x_center': x_center,
            'y_center': y_center,
            'width': width,
            'height': height,
            'confidence': 1.0,  # Ground truth luôn = 1
            'class_name': signal_class,
            'snr_db': signal['snr_db']
        })
    
    return yolo_annotations

# Sử dụng
yolo_annos = create_yolo_annotations(annotation)
for anno in yolo_annos:
    print(f"Class: {anno['class_name']} ({anno['class_id']})")
    print(f"  Position: ({anno['x_center']:.3f}, {anno['y_center']:.3f})")
    print(f"  Size: ({anno['width']:.3f}, {anno['height']:.3f})")
    print(f"  SNR: {anno['snr_db']:.2f} dB\n")
```

---

## 📊 Tóm Tắt Hệ Thống Annotation

| Yếu Tố | Ý Nghĩa | Đơn Vị | Phạm Vi |
|--------|---------|--------|---------|
| `fc` | Offset tần số từ tân số trung tâm | Hz | -BW/2 đến +BW/2 |
| `bw` | Băng thông tín hiệu | Hz | 1-50 MHz |
| `power` | Công suất tương đối | [0-1] | yếu → mạnh |
| `start_time` | Thời gian bắt đầu | s | 0 đến duration |
| `duration` | Thời gian tồn tại | s | ms → 100ms |
| `snr_db` | Tỷ lệ tín hiệu/nhiễu | dB | -20 → +10 |
| `modulation` | Kiểu modulation | - | dsss, fhss |

---

## 🏆 Các Loại Tín Hiệu

### **Drones (DJI)**
```json
[
  "DJI_Mavic_Air",      // Modulation: DSSS, BW: 10-50 MHz
  "DJI_Mavic_Pro",      // Modulation: DSSS
  "DJI_Phantom_3",
  "DJI_Phantom_4",
  "DJI_Inspire",
  "DJI_Spark"
]
```

### **Interference (Nhiễu)**
```json
[
  "WiFi",               // Modulation: FHSS, BW: 1-10 MHz
  "Bluetooth",          // Modulation: FHSS
  "Other_Interference", // Modulation: FHSS
  "Background"          // Modulation: FHSS
]
```

---

## 💾 Kích Thước Dữ Liệu

Ví dụ với **100 train samples/band**:

```
raw_iq/2.4GHz/train/:
  - 100 × 0.05s × 200MHz × 8 bytes (complex64) = ~8 MB

spectrograms/2.4GHz/train/:
  - 100 × 256×256 × 4 bytes (float32) = ~26 MB

annotations/2.4GHz/train/:
  - 100 × ~0.5 KB (JSON) = ~0.05 MB

---
Tổng 1 band (train+val+test): ~60 MB
Tổng 3 bands: ~180 MB
```

---

## 🔄 Workflow: Từ Raw IQ đến Training

```
1. Raw IQ Data (train_2.4GHz_00008.npy)
   ↓
2. SignalProcessor.iq_to_spectrogram()
   ↓
3. Spectrogram (train_2.4GHz_00008.npy)
   ↓
4. YOLO Dataset: 
   - Load spectrogram
   - Load annotation
   - Generate bounding boxes (YOLO format)
   ↓
5. YOLO Model Training
```

---

## ⚠️ Lưu Ý Quan Trọng

1. **Cùng Annotation cho cả IQ lẫn Spectrogram**
   - 1 tệp JSON dùng cho cả 2 loại dữ liệu
   - Không cần tạo separate annotation files

2. **Raw IQ chỉ cho Preprocessing**
   - Có thể xóa sau khi tạo spectrogram
   - Hoặc lưu lại để tạo augmentation

3. **Spectrogram để Training**
   - YOLO model input là spectrogram (ảnh)
   - Kích thước cố định: 256×256

4. **JSON Annotation chứa:**
   - Metadata: band, split, sample_rate
   - Ground truth signals: class, fc, bw, power, modulation, snr_db
   - Không chứa bounding boxes (tạo on-the-fly khi training)

