import torch
import numpy as np

class Config:
    """
    Cấu hình cho hệ thống phát hiện và phân loại tín hiệu UAV/Drone
    """
    
    # =============== Cấu hình thiết bị ===============
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # =============== Cấu hình tín hiệu ===============
    # Các băng tần và băng thông
    FREQ_BANDS = {
        '900MHz': {
            'center_freq': 915e6,  # 915 MHz
            'bandwidth': 25e6,      # 25 MHz
            'sample_rate': 25e6
        },
        '2.4GHz': {
            'center_freq': 2.4e9,   # 2.4 GHz
            'bandwidth': 200e6,     # 200 MHz
            'sample_rate': 200e6
        },
        '5.8GHz': {
            'center_freq': 5.8e9,   # 5.8 GHz
            'bandwidth': 200e6,     # 200 MHz
            'sample_rate': 200e6
        }
    }
    
    # =============== Cấu hình Spectrogram ===============
    FFT_SIZE = 256
    TIME_STEPS = 256
    INPUT_SIZE = (FFT_SIZE, TIME_STEPS)  # (frequency bins, time steps)
    
    # Overlap cho STFT
    HOP_LENGTH = FFT_SIZE // 4
    WINDOW = 'hann'
    
    # =============== Cấu hình Dataset ===============
    # Các loại drone DJI
    DRONE_CLASSES = [
        'DJI_Mavic_Air',
        'DJI_Mavic_Pro',
        'DJI_Phantom_3',
        'DJI_Phantom_4',
        'DJI_Inspire',
        'DJI_Spark',
        'WiFi',
        'Bluetooth',
        'Other_Interference',
        'Background'
    ]
    
    NUM_CLASSES = len(DRONE_CLASSES)
    CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(DRONE_CLASSES)}
    IDX_TO_CLASS = {idx: cls for cls, idx in CLASS_TO_IDX.items()}
    
    # =============== Cấu hình YOLO ===============
    # Grid configuration
    GRID_SIZE = 16  # S x S grid (paper sử dụng 16x16)
    NUM_BOXES = 2   # B bounding boxes per grid cell
    
    # Output shape: S x S x (B x [C, x, y, w, h] + P)
    # C: confidence, x,y: center coordinates, w,h: width and height, P: class probabilities
    OUTPUT_SIZE = GRID_SIZE * GRID_SIZE * (NUM_BOXES * 5 + NUM_CLASSES)
    
    # Detection thresholds
    CONF_THRESHOLD = 0.4    # Confidence threshold
    NMS_THRESHOLD = 0.5     # Non-maximum suppression threshold
    IOU_THRESHOLD = 0.5     # IoU threshold for detection
    
    # =============== Cấu hình Training ===============
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 5e-4
    
    # Learning rate scheduler
    LR_SCHEDULER = 'cosine'  # 'step', 'cosine', 'plateau'
    LR_STEP_SIZE = 30
    LR_GAMMA = 0.1
    
    # Early stopping
    PATIENCE = 15
    MIN_DELTA = 1e-4
    
    # =============== Cấu hình Loss ===============
    # Loss weights (theo paper YOLO)
    LAMBDA_COORD = 5.0      # Weight for coordinate loss
    LAMBDA_NOOBJ = 0.5      # Weight for no-object confidence loss
    LAMBDA_OBJ = 1.0        # Weight for object confidence loss
    LAMBDA_CLASS = 1.0      # Weight for classification loss
    
    # =============== Cấu hình Data Augmentation ===============
    AUGMENTATION = {
        'noise_std_range': (0.01, 0.1),     # AWGN noise
        'snr_range': (-20, 10),              # SNR in dB
        'freq_shift_range': (-0.1, 0.1),     # Frequency shift (normalized)
        'time_shift_range': (-0.1, 0.1),     # Time shift (normalized)
        'scaling_range': (0.8, 1.2),         # Amplitude scaling
    }
    
    # =============== Cấu hình paths ===============
    DATA_ROOT = './data2'
    DATASET_PATH = './data/raw_iq'
    PROCESSED_PATH = './data/processed'
    ANNOTATION_PATH = './data/annotations'
    
    CHECKPOINT_DIR = './checkpoints'
    LOG_DIR = './logs'
    RESULT_DIR = './results'
    
    # =============== Cấu hình cho inference ===============
    MAX_DETECTIONS = 20     # Maximum number of detections per image
    
    # Signal feature extraction
    EXTRACT_FEATURES = True
    FEATURES = ['toa', 'tod', 'fc', 'bw', 'power', 'snr']
    
    @classmethod
    def get_band_config(cls, band_name):
        """Lấy cấu hình cho băng tần cụ thể"""
        if band_name not in cls.FREQ_BANDS:
            raise ValueError(f"Unknown frequency band: {band_name}")
        return cls.FREQ_BANDS[band_name]
    
    @classmethod
    def print_config(cls):
        """In ra cấu hình hiện tại"""
        print("=" * 50)
        print("Configuration Settings")
        print("=" * 50)
        print(f"Device: {cls.DEVICE}")
        print(f"Input Size: {cls.INPUT_SIZE}")
        print(f"Grid Size: {cls.GRID_SIZE}")
        print(f"Number of Classes: {cls.NUM_CLASSES}")
        print(f"Batch Size: {cls.BATCH_SIZE}")
        print(f"Learning Rate: {cls.LEARNING_RATE}")
        print(f"Number of Epochs: {cls.NUM_EPOCHS}")
        print("=" * 50)