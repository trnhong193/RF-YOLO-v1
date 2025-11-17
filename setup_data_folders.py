"""
Script để tạo cấu trúc folder cho dữ liệu training
Tạo các thư mục cần thiết cho lưu trữ dữ liệu IQ, Spectrogram và Annotations
"""

import os
from pathlib import Path
from config import Config


class DataFolderSetup:
    """
    Lớp để thiết lập cấu trúc folder dữ liệu training
    """
    
    def __init__(self, data_root='./data'):
        """
        Khởi tạo DataFolderSetup
        
        Args:
            data_root (str): Đường dẫn gốc để lưu dữ liệu (default: ./data)
        """
        self.data_root = Path(data_root)
        self.config = Config()
        self.folders_created = []
        self.errors = []
    
    def get_folder_structure(self):
        """
        Trả về cấu trúc folder cần tạo
        
        Returns:
            dict: Cấu trúc folder lồng nhau
        """
        freq_bands = list(self.config.FREQ_BANDS.keys())
        data_types = ['raw_iq', 'spectrograms', 'annotations']
        modes = ['train', 'val', 'test']
        
        structure = {}
        
        for data_type in data_types:
            structure[data_type] = {}
            for band in freq_bands:
                structure[data_type][band] = modes
        
        return structure
    
    def create_folders(self):
        """
        Tạo toàn bộ cấu trúc folder
        
        Returns:
            dict: Thông tin về các folder đã tạo
        """
        structure = self.get_folder_structure()
        
        print(f"📁 Bắt đầu tạo cấu trúc folder trong: {self.data_root}")
        print("=" * 60)
        
        try:
            # Tạo thư mục gốc
            self.data_root.mkdir(parents=True, exist_ok=True)
            print(f"✓ Tạo thư mục gốc: {self.data_root}")
            
            # Tạo các thư mục con
            for data_type, bands in structure.items():
                data_type_path = self.data_root / data_type
                data_type_path.mkdir(parents=True, exist_ok=True)
                print(f"\n✓ Tạo thư mục: {data_type_path}")
                
                for band, modes in bands.items():
                    band_path = data_type_path / band
                    band_path.mkdir(parents=True, exist_ok=True)
                    print(f"  ├─ ✓ {band}")
                    
                    for mode in modes:
                        mode_path = band_path / mode
                        mode_path.mkdir(parents=True, exist_ok=True)
                        self.folders_created.append(str(mode_path))
                        print(f"  │  ├─ {mode}/")
        
        except Exception as e:
            self.errors.append(f"Lỗi khi tạo folder: {str(e)}")
            print(f"❌ Lỗi: {str(e)}")
            return False
        
        return True
    
    def print_summary(self):
        """
        In tóm tắt các folder đã tạo
        """
        print("\n" + "=" * 60)
        print("📊 TÓM TẮT SETUP")
        print("=" * 60)
        print(f"✓ Thư mục gốc: {self.data_root}")
        print(f"✓ Tổng số folder tạo: {len(self.folders_created)}")
        print(f"✓ Các băng tần: {', '.join(self.config.FREQ_BANDS.keys())}")
        print(f"✓ Các chế độ: train, val, test")
        print(f"✓ Các loại dữ liệu: raw_iq, spectrograms, annotations")
        
        if self.errors:
            print("\n⚠️ CÁC LỖI GẶP PHẢI:")
            for error in self.errors:
                print(f"  - {error}")
        else:
            print("\n✅ Tất cả folder đã được tạo thành công!")
        
        print("\n📁 CẤU TRÚC FOLDER:")
        print("""
data/
├── raw_iq/
│   ├── 900MHz/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── 2.4GHz/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── 5.8GHz/
│       ├── train/
│       ├── val/
│       └── test/
├── spectrograms/
│   ├── 900MHz/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── 2.4GHz/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── 5.8GHz/
│       ├── train/
│       ├── val/
│       └── test/
└── annotations/
    ├── 900MHz/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── 2.4GHz/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── 5.8GHz/
        ├── train/
        ├── val/
        └── test/
        """)
    
    def get_folder_path(self, data_type, band, mode):
        """
        Lấy đường dẫn của một folder cụ thể
        
        Args:
            data_type (str): Loại dữ liệu ('raw_iq', 'spectrograms', 'annotations')
            band (str): Băng tần ('900MHz', '2.4GHz', '5.8GHz')
            mode (str): Chế độ ('train', 'val', 'test')
        
        Returns:
            Path: Đường dẫn của folder
        """
        return self.data_root / data_type / band / mode
    
    def verify_structure(self):
        """
        Kiểm tra xem tất cả các folder đã được tạo hay chưa
        
        Returns:
            bool: True nếu tất cả folder tồn tại, False nếu có folder bị thiếu
        """
        structure = self.get_folder_structure()
        missing_folders = []
        
        for data_type, bands in structure.items():
            for band, modes in bands.items():
                for mode in modes:
                    folder_path = self.get_folder_path(data_type, band, mode)
                    if not folder_path.exists():
                        missing_folders.append(str(folder_path))
        
        if missing_folders:
            print(f"❌ Các folder bị thiếu: {len(missing_folders)}")
            for folder in missing_folders[:5]:
                print(f"  - {folder}")
            return False
        else:
            print("✅ Tất cả các folder đã tồn tại!")
            return True


def main():
    """
    Hàm chính để thiết lập cấu trúc folder
    """
    # Tạo instance của DataFolderSetup
    setup = DataFolderSetup(data_root='./data')
    
    # Tạo các folder
    success = setup.create_folders()
    
    # In tóm tắt
    setup.print_summary()
    
    # Kiểm tra cấu trúc
    if success:
        print("\n🔍 Đang kiểm tra cấu trúc...")
        setup.verify_structure()
    
    return setup


if __name__ == '__main__':
    setup = main()
