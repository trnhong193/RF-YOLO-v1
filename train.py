import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json
from datetime import datetime

from config import Config
from model import YOLOLite, YOLOLoss
from dataset import create_dataloaders
from utils import AverageMeter, save_checkpoint, load_checkpoint

class Trainer:
    """
    Trainer cho YOLO drone detection model
    """
    
    def __init__(self, config=None, resume=None):
        self.config = config or Config()
        self.device = self.config.DEVICE
        
        # Create directories
        self._create_directories()
        
        # Initialize model
        print("Initializing model...")
        self.model = YOLOLite(config=self.config).to(self.device)
        
        # Initialize loss
        self.criterion = YOLOLoss(config=self.config)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
        
        # Learning rate scheduler
        if self.config.LR_SCHEDULER == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.LR_STEP_SIZE,
                gamma=self.config.LR_GAMMA
            )
        elif self.config.LR_SCHEDULER == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.NUM_EPOCHS
            )
        elif self.config.LR_SCHEDULER == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5
            )
        
        # Training state
        self.start_epoch = 0
        self.best_loss = float('inf')
        self.epochs_no_improve = 0
        
        # Resume from checkpoint if provided
        if resume:
            self._resume_from_checkpoint(resume)
        
        # Tensorboard writer
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        print(f"Model initialized. Total parameters: {self._count_parameters()}")
    
    def _create_directories(self):
        """Tạo các thư mục cần thiết"""
        self.checkpoint_dir = Path(self.config.CHECKPOINT_DIR)
        self.log_dir = Path(self.config.LOG_DIR)
        self.result_dir = Path(self.config.RESULT_DIR)
        
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamped subdirectories
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_dir = self.log_dir / timestamp
        self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def _count_parameters(self):
        """Đếm số lượng parameters"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def _resume_from_checkpoint(self, checkpoint_path):
        """Resume training từ checkpoint"""
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = load_checkpoint(checkpoint_path, self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Resumed from epoch {self.start_epoch}")
    
    def train(self, train_loader, val_loader):
        """
        Main training loop
        """
        print("Starting training...")
        self.config.print_config()
        
        for epoch in range(self.start_epoch, self.config.NUM_EPOCHS):
            print(f"\nEpoch {epoch + 1}/{self.config.NUM_EPOCHS}")
            print("-" * 50)
            
            # Train one epoch
            train_loss_dict = self._train_epoch(train_loader, epoch)
            
            # Validate
            val_loss_dict = self._validate(val_loader, epoch)
            
            # Log metrics
            self._log_metrics(train_loss_dict, val_loss_dict, epoch)
            
            # Update learning rate
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss_dict['total_loss'])
            else:
                self.scheduler.step()
            
            # Save checkpoint
            is_best = val_loss_dict['total_loss'] < self.best_loss
            if is_best:
                self.best_loss = val_loss_dict['total_loss']
                self.epochs_no_improve = 0
            else:
                self.epochs_no_improve += 1
            
            self._save_checkpoint(epoch, is_best, val_loss_dict['total_loss'])
            
            # Early stopping
            if self.epochs_no_improve >= self.config.PATIENCE:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        print("\nTraining completed!")
        self.writer.close()
    
    def _train_epoch(self, train_loader, epoch):
        """Train one epoch"""
        self.model.train()
        
        loss_meters = {
            'total_loss': AverageMeter(),
            'coord_loss': AverageMeter(),
            'obj_conf_loss': AverageMeter(),
            'noobj_conf_loss': AverageMeter(),
            'class_loss': AverageMeter()
        }
        
        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
        
        for batch_idx, (spectrograms, targets) in enumerate(pbar):
            # Move to device
            spectrograms = spectrograms.to(self.device)
            
            # Extract grid targets
            grid_targets = torch.stack([t['grid_targets'] for t in targets]).to(self.device)
            
            # Forward pass
            predictions = self.model(spectrograms)
            
            # Calculate loss
            loss, loss_dict = self.criterion(predictions, grid_targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            
            self.optimizer.step()
            
            # Update meters
            batch_size = spectrograms.size(0)
            for key in loss_meters.keys():
                loss_meters[key].update(loss_dict[key], batch_size)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss_meters['total_loss'].avg:.4f}",
                'coord': f"{loss_meters['coord_loss'].avg:.4f}",
                'obj': f"{loss_meters['obj_conf_loss'].avg:.4f}",
                'noobj': f"{loss_meters['noobj_conf_loss'].avg:.4f}",
                'class': f"{loss_meters['class_loss'].avg:.4f}"
            })
        
        # Return average losses
        return {key: meter.avg for key, meter in loss_meters.items()}
    
    def _validate(self, val_loader, epoch):
        """Validate model"""
        self.model.eval()
        
        loss_meters = {
            'total_loss': AverageMeter(),
            'coord_loss': AverageMeter(),
            'obj_conf_loss': AverageMeter(),
            'noobj_conf_loss': AverageMeter(),
            'class_loss': AverageMeter()
        }
        
        pbar = tqdm(val_loader, desc=f"Validation Epoch {epoch + 1}")
        
        with torch.no_grad():
            for batch_idx, (spectrograms, targets) in enumerate(pbar):
                # Move to device
                spectrograms = spectrograms.to(self.device)
                grid_targets = torch.stack([t['grid_targets'] for t in targets]).to(self.device)
                
                # Forward pass
                predictions = self.model(spectrograms)
                
                # Calculate loss
                loss, loss_dict = self.criterion(predictions, grid_targets)
                
                # Update meters
                batch_size = spectrograms.size(0)
                for key in loss_meters.keys():
                    loss_meters[key].update(loss_dict[key], batch_size)
                
                # Update progress bar
                pbar.set_postfix({
                    'val_loss': f"{loss_meters['total_loss'].avg:.4f}"
                })
        
        return {key: meter.avg for key, meter in loss_meters.items()}
    
    def _log_metrics(self, train_loss_dict, val_loss_dict, epoch):
        """Log metrics to tensorboard"""
        # Log losses
        for key in train_loss_dict.keys():
            self.writer.add_scalars(
                f'Loss/{key}',
                {
                    'train': train_loss_dict[key],
                    'val': val_loss_dict[key]
                },
                epoch
            )
        
        # Log learning rate
        current_lr = self.optimizer.param_groups[0]['lr']
        self.writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        # Print summary
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"Train Loss: {train_loss_dict['total_loss']:.4f}")
        print(f"Val Loss: {val_loss_dict['total_loss']:.4f}")
        print(f"Learning Rate: {current_lr:.6f}")
    
    def _save_checkpoint(self, epoch, is_best, val_loss):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_loss': self.best_loss,
            'config': self.config.__dict__
        }
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch + 1}.pth'
        save_checkpoint(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            save_checkpoint(checkpoint, best_path)
            print(f"Saved best model with val_loss: {val_loss:.4f}")
        
        # Keep only last N checkpoints
        self._cleanup_checkpoints(keep_last=5)
    
    def _cleanup_checkpoints(self, keep_last=5):
        """Xóa các checkpoint cũ, chỉ giữ lại N checkpoint gần nhất"""
        checkpoints = sorted(
            self.checkpoint_dir.glob('checkpoint_epoch_*.pth'),
            key=lambda x: x.stat().st_mtime
        )
        
        if len(checkpoints) > keep_last:
            for ckpt in checkpoints[:-keep_last]:
                ckpt.unlink()


def main():
    """Main training function"""
    # Initialize config
    config = Config()
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        config,
        use_synthetic=True  # Set to False khi có dữ liệu thực
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Initialize trainer
    trainer = Trainer(config=config)
    
    # Start training
    trainer.train(train_loader, val_loader)


if __name__ == '__main__':
    main()