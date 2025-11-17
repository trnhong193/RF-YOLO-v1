# 📊 HIỂU ANNOTATION - TÓM TẮT

## ❓ Annotation cho Raw IQ có ý nghĩa gì?

Raw IQ annotation (JSON) chứa **metadata về tín hiệu** được tạo ra:

```json
{
  "sample_id": "train_2.4GHz_00008",
  "band": "2.4GHz",
  "split": "train",
  "sample_rate": 200000000.0,        // 200 MHz
  "duration": 0.05,                   // 50 ms
  "num_signals": 1,
  
  "signals": [
    {
      "class": "DJI_Spark",                      // ← Loại drone/interference
      "type": "drone",                           // ← drone hoặc interference
      "fc": 23997587.62,                         // ← Offset tần số từ center (Hz)
      "bw": 19147835.98,                         // ← Băng thông tín hiệu (Hz)
      "power": 0.99,                             // ← Công suất tương đối [0-1]
      "modulation": "dsss",                      // ← DSSS hoặc FHSS
      "start_time": 0.0034,                      // ← Bắt đầu lúc 3.4ms
      "duration": 0.0216,                        // ← Tồn tại 21.6ms
      "center_freq": 2400000000.0,               // ← Tần số trung tâm (2.4 GHz)
      "snr_db": -6.1                             // ← Tỷ lệ tín hiệu/nhiễu
    }
  ]
}
```

### Ý Nghĩa Các Trường:

| Trường | Ý Nghĩa | Ví Dụ |
|--------|---------|--------|
| `fc` | Offset tần số từ tần số trung tâm | 24 MHz offset → Tần số thực = 2.4GHz + 24MHz = 2.424GHz |
| `bw` | Chiếm bao nhiêu MHz trong phổ | 19 MHz = signal rộng 19 MHz |
| `power` | Mạnh/yếu (normalized) | 0.99 = gần như mạnh nhất |
| `modulation` | Kiểu điều chế | DSSS (Drone thường dùng), FHSS (WiFi/BT) |
| `start_time` | Bắt đầu lúc mấy giây | 0.0034s = 3.4ms |
| `duration` | Tồn tại bao lâu | 0.0216s = 21.6ms |
| `snr_db` | Tín hiệu so với nhiễu | -6dB = khó phát hiện, 10dB = dễ phát hiện |

---

## ❓ Annotation của Spectrogram Như Nào?

**Cùng một file annotation cho cả Raw IQ và Spectrogram!**

Raw IQ → (Xử lý STFT) → Spectrogram → (Sử dụng cùng annotation)

### Các Bước Chuyển Đổi:

```
1️⃣ Raw IQ data (complex 1D signal)
   ↓
   - Apply STFT (Short-Time Fourier Transform)
   - Convert to magnitude spectrogram
   - Normalize to [0, 1]
   ↓
2️⃣ Spectrogram (2D image: 256×256)
   - X-axis: Time steps
   - Y-axis: Frequency bins
   
3️⃣ Sử dụng cùng annotation để tạo bounding boxes
   - Ánh xạ (time, frequency) → (x, y) trên ảnh
```

### Ví Dụ:

```python
# Raw IQ annotation signal parameters:
{
  "fc": 24e6,              # Offset 24 MHz
  "bw": 19.15e6,           # Băng thông 19.15 MHz
  "start_time": 0.0034s,   # Bắt đầu 3.4ms
  "duration": 0.0216s      # Tồn tại 21.6ms
}

# Chuyển đổi thành bounding box trên spectrogram (256×256):
{
  "x_center": 0.135,       # 3.4ms / 50ms = 6.8% → sau khi cộng duration → 13.5%
  "y_center": 0.512,       # 24MHz offset / center_freq → center
  "width": 0.432,          # 21.6ms / 50ms = 43.2%
  "height": 0.798,         # 19.15MHz / bandwidth → 79.8%
}

# Pixel coordinates trên spectrogram 256×256:
x_pixel = 0.135 × 256 = 34.6 px
y_pixel = 0.512 × 256 = 131.1 px
width_pixel = 0.432 × 256 = 110.6 px
height_pixel = 0.798 × 256 = 204.3 px
```

---

## 📁 Vị Trí Lưu Trữ Annotation

```
data/
├── raw_iq/2.4GHz/train/
│   └── train_2.4GHz_00008.npy      ← IQ samples (complex)
│
├── spectrograms/2.4GHz/train/
│   └── train_2.4GHz_00008.npy      ← Spectrogram (ảnh 256×256)
│
└── annotations/2.4GHz/train/
    └── train_2.4GHz_00008.json     ← ✅ ANNOTATION (chung cho cả hai)
```

**Một file annotation cho cả Raw IQ và Spectrogram!**

---

## 🎯 Để Training YOLO

### 1. Load Spectrogram + Annotation

```python
import numpy as np
import json

# Load spectrogram
spec = np.load('data/spectrograms/2.4GHz/train/train_2.4GHz_00008.npy')

# Load annotation
with open('data/annotations/2.4GHz/train/train_2.4GHz_00008.json') as f:
    anno = json.load(f)
```

### 2. Chuyển Annotation thành YOLO Format

```
<class_id> <x_center_norm> <y_center_norm> <width_norm> <height_norm>

0 0.135 0.512 0.432 0.798
```

### 3. Lưu thành .txt File (cho YOLO training)

```
data/yolo_labels/2.4GHz/train/
└── train_2.4GHz_00008.txt  ← YOLO format labels
```

---

## 📊 Quy Trình Hoàn Chỉnh

```
generate_synthetic_data.py
  ↓
  ├─ Raw IQ (.npy)
  ├─ Spectrogram (.npy)
  └─ Annotation (.json) ← Chứa tất cả signal info
  
  ↓
  
annotation_demo.py
  ↓
  └─ Convert to YOLO format (.txt)
  
  ↓
  
YOLO Training
```

---

## 💡 Tóm Tắt

| Dữ Liệu | Format | Ý Nghĩa | Vị Trí |
|---------|--------|---------|--------|
| **Raw IQ** | `.npy` (complex) | Tín hiệu thô được tạo | `raw_iq/{band}/{split}/` |
| **Spectrogram** | `.npy` (float) | Ảnh (256×256) cho training | `spectrograms/{band}/{split}/` |
| **Annotation** | `.json` | Ground truth signals info | `annotations/{band}/{split}/` |
| **YOLO Labels** | `.txt` | Bounding boxes (YOLO format) | `yolo_labels/{band}/{split}/` |

**Raw IQ và Spectrogram dùng CÙNG MỘT annotation JSON!**

---

## 🚀 Chạy Demo

```bash
python annotation_demo.py
```

Sẽ:
- ✅ Load một sample
- ✅ In annotation thông tin
- ✅ Vẽ spectrogram với bounding boxes
- ✅ Export YOLO labels cho toàn bộ dataset
