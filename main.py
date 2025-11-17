"""
Main script for Drone Signal Detection and Classification
"""

import argparse
import sys
from pathlib import Path

from config import Config
from utils import set_seed

def train_model(args):
    """Train the model"""
    from train import Trainer
    from dataset import create_dataloaders
    
    config = Config()
    config.BATCH_SIZE = args.batch_size
    config.NUM_EPOCHS = args.epochs
    config.LEARNING_RATE = args.lr
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, _ = create_dataloaders(
        config,
        use_synthetic=args.use_synthetic
    )
    
    # Initialize trainer
    trainer = Trainer(config=config, resume=args.resume)
    
    # Start training
    trainer.train(train_loader, val_loader)
    
    print("\nTraining completed successfully!")


def evaluate_model(args):
    """Evaluate the model"""
    from evaluate import Evaluator
    from dataset import create_dataloaders
    
    config = Config()
    
    # Create test dataloader
    print("Loading test data...")
    _, _, test_loader = create_dataloaders(
        config,
        batch_size=args.batch_size,
        use_synthetic=args.use_synthetic
    )
    
    # Initialize evaluator
    evaluator = Evaluator(args.checkpoint, config=config)
    
    # Run evaluation
    if args.snr_eval:
        evaluator.evaluate_snr_performance(test_loader)
    else:
        evaluator.evaluate(test_loader, save_results=True)


def inference_demo(args):
    """Run inference demo"""
    from inference import demo_detection
    
    print("Running inference demo...")
    demo_detection()


def process_iq_file(args):
    """Process IQ file and detect drones"""
    import numpy as np
    from inference import DroneDetector
    from config import Config
    
    config = Config()
    
    # Load IQ file
    print(f"Loading IQ file: {args.iq_file}")
    iq_samples = np.load(args.iq_file)
    
    print(f"IQ samples shape: {iq_samples.shape}")
    print(f"Sample rate: {args.sample_rate} Hz")
    print(f"Frequency band: {args.band}")
    
    # Initialize detector
    detector = DroneDetector(args.checkpoint, config=config)
    
    # Run detection
    print("\nRunning detection...")
    detections, spectrogram = detector.detect_from_iq(
        iq_samples,
        sample_rate=args.sample_rate,
        band=args.band
    )
    
    print(f"\nDetected {len(detections)} signals:")
    for i, det in enumerate(detections):
        print(f"\n  Detection {i+1}:")
        print(f"    Class: {det['class']}")
        print(f"    Confidence: {det['confidence']:.3f}")
        if 'features' in det:
            features = det['features']
            print(f"    Center Frequency: {features['fc']/1e6:.2f} MHz")
            print(f"    Bandwidth: {features['bw']/1e6:.2f} MHz")
            print(f"    SNR: {features['snr']:.1f} dB")
            print(f"    TOA: {features['toa']:.3f}")
            print(f"    TOD: {features['tod']:.3f}")
    
    # Visualize
    if args.visualize:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        viz_path = output_dir / f"{Path(args.iq_file).stem}_detection.png"
        detector.visualize_detections(
            spectrogram,
            detections,
            save_path=viz_path,
            title=f"Detection Results: {Path(args.iq_file).name}"
        )
        
        # Save detections
        json_path = output_dir / f"{Path(args.iq_file).stem}_detections.json"
        detector.save_detections(detections, json_path)


def main():
    parser = argparse.ArgumentParser(
        description='Drone Signal Detection and Classification using YOLO'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--batch_size', type=int, default=32,
                             help='Batch size')
    train_parser.add_argument('--epochs', type=int, default=100,
                             help='Number of epochs')
    train_parser.add_argument('--lr', type=float, default=0.001,
                             help='Learning rate')
    train_parser.add_argument('--use_synthetic', action='store_true',
                             help='Use synthetic dataset')
    train_parser.add_argument('--resume', type=str, default=None,
                             help='Resume from checkpoint')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate the model')
    eval_parser.add_argument('--checkpoint', type=str, required=True,
                            help='Path to model checkpoint')
    eval_parser.add_argument('--batch_size', type=int, default=32,
                            help='Batch size')
    eval_parser.add_argument('--use_synthetic', action='store_true',
                            help='Use synthetic dataset')
    eval_parser.add_argument('--snr_eval', action='store_true',
                            help='Evaluate across SNR range')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run inference demo')
    
    # Process IQ file command
    process_parser = subparsers.add_parser('process', help='Process IQ file')
    process_parser.add_argument('--iq_file', type=str, required=True,
                               help='Path to IQ file (.npy)')
    process_parser.add_argument('--checkpoint', type=str, required=True,
                               help='Path to model checkpoint')
    process_parser.add_argument('--sample_rate', type=float, default=200e6,
                               help='Sample rate in Hz')
    process_parser.add_argument('--band', type=str, default='2.4GHz',
                               choices=['900MHz', '2.4GHz', '5.8GHz'],
                               help='Frequency band')
    process_parser.add_argument('--visualize', action='store_true',
                               help='Visualize detections')
    process_parser.add_argument('--output_dir', type=str, default='./results',
                               help='Output directory')
    
    # Global arguments
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Execute command
    if args.command == 'train':
        train_model(args)
    elif args.command == 'evaluate':
        evaluate_model(args)
    elif args.command == 'demo':
        inference_demo(args)
    elif args.command == 'process':
        process_iq_file(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()