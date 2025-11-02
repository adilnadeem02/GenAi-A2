"""
Training script for Diffusion Transformer and U-Net baseline
"""

import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
from tqdm import tqdm
from diffusion_transformer import SiT_Small, SiT_Medium
from unet_baseline import UNet
from diffusion_process import DiffusionProcess
from utils import get_data_loaders, save_images


def train_epoch(model, diffusion, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for images, _ in pbar:
        images = images.to(device)
        batch_size = images.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device)
        
        # Sample noise
        noise = torch.randn_like(images)
        
        # Forward diffusion: add noise to images
        noisy_images = diffusion.q_sample(images, t, noise)
        
        # Predict noise (or v for v-prediction)
        optimizer.zero_grad()
        
        # Model prediction
        pred = model(noisy_images, t)
        
        # Compute loss (v-prediction or noise prediction)
        # For v-prediction:
        v_target = diffusion.compute_v_target(images, noise, t)
        loss = criterion(pred, v_target)
        
        # For noise prediction (alternative):
        # loss = criterion(pred, noise)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / num_batches


def save_checkpoint(model, optimizer, epoch, loss, checkpoint_dir, is_best=False):
    """Save model checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    
    # Save latest checkpoint
    latest_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, latest_path)
    
    # Save epoch checkpoint
    epoch_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
    torch.save(checkpoint, epoch_path)
    
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'checkpoint_best.pth')
        torch.save(checkpoint, best_path)
    
    print(f'Checkpoint saved: {epoch_path}')


def load_checkpoint(model, optimizer, checkpoint_path, device):
    """Load model checkpoint"""
    if not os.path.exists(checkpoint_path):
        return 0, float('inf')
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    best_loss = checkpoint.get('loss', float('inf'))
    
    print(f'Checkpoint loaded: {checkpoint_path}, Resuming from epoch {epoch}')
    return epoch, best_loss


def sample_images(model, diffusion, device, num_samples=16, img_size=32, num_steps=50):
    """Generate sample images"""
    model.eval()
    
    with torch.no_grad():
        # Start from noise
        shape = (num_samples, 3, img_size, img_size)
        samples = diffusion.p_sample_loop(model, shape, device, num_steps=num_steps)
        
    return samples


def main():
    parser = argparse.ArgumentParser(description='Train Diffusion Transformer')
    parser.add_argument('--model_type', type=str, default='sit_small', choices=['sit_small', 'sit_medium', 'unet'],
                        help='Model type to train')
    parser.add_argument('--checkpoint_dir', type=str, default='../checkpoints/diffusion',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--img_size', type=int, default=32,
                        help='Image size')
    parser.add_argument('--timesteps', type=int, default=1000,
                        help='Number of diffusion timesteps')
    parser.add_argument('--sample_interval', type=int, default=10,
                        help='Interval for sampling images')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create data loaders
    print("Loading CIFAR-10 subset (cat and dog)...")
    train_loader, test_loader = get_data_loaders(batch_size=args.batch_size)
    
    # Initialize diffusion process
    diffusion = DiffusionProcess(timesteps=args.timesteps, beta_schedule='cosine')
    
    # Initialize model
    if args.model_type == 'sit_small':
        model = SiT_Small(img_size=args.img_size).to(device)
        model_name = 'SiT_Small'
    elif args.model_type == 'sit_medium':
        model = SiT_Medium(img_size=args.img_size).to(device)
        model_name = 'SiT_Medium'
    elif args.model_type == 'unet':
        model = UNet().to(device)
        model_name = 'UNet'
    
    print(f"Model: {model_name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss function
    criterion = nn.MSELoss()
    
    # Optimizer (AdamW as per paper)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Resume from checkpoint
    start_epoch = 0
    best_loss = float('inf')
    checkpoint_dir = os.path.join(args.checkpoint_dir, model_name.lower())
    
    if args.resume:
        start_epoch, best_loss = load_checkpoint(model, optimizer, args.resume, device)
    
    # Training loop
    print(f"Starting training from epoch {start_epoch}...")
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss = train_epoch(model, diffusion, train_loader, criterion, optimizer, device, epoch + 1)
        
        # Update learning rate
        scheduler.step()
        
        print(f'Epoch [{epoch+1}/{args.epochs}] - Loss: {train_loss:.4f}')
        
        # Save checkpoint
        is_best = train_loss < best_loss
        if is_best:
            best_loss = train_loss
        
        save_checkpoint(model, optimizer, epoch + 1, train_loss, checkpoint_dir, is_best)
        
        # Sample images
        if (epoch + 1) % args.sample_interval == 0:
            print("Generating samples...")
            samples = sample_images(model, diffusion, device, num_samples=16, 
                                   img_size=args.img_size, num_steps=50)
            
            os.makedirs(os.path.join(checkpoint_dir, 'samples'), exist_ok=True)
            save_images(
                samples,
                os.path.join(checkpoint_dir, 'samples', f'samples_epoch_{epoch+1}.png'),
                nrow=4
            )
            print(f"Samples saved to {checkpoint_dir}/samples/samples_epoch_{epoch+1}.png")
    
    print("Training completed!")


if __name__ == '__main__':
    main()
