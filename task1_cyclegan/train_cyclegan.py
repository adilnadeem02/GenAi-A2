"""
Training script for CycleGAN model
Supports checkpointing, resuming, and saving weights every epoch
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import os
import argparse
from datetime import datetime
from cyclegan_model import CycleGAN
from utils import get_data_loaders, save_image, download_kaggle_dataset


class GANLoss(nn.Module):
    """GAN loss (LSGAN)"""
    
    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.loss = nn.MSELoss()
    
    def __call__(self, prediction, target_is_real):
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        target_tensor = target_tensor.expand_as(prediction)
        loss = self.loss(prediction, target_tensor)
        return loss


class LambdaLR:
    """Learning rate scheduler"""
    
    def __init__(self, n_epochs, offset, decay_start_epoch):
        assert (n_epochs - decay_start_epoch) > 0, "Decay must start before the training session ends!"
        self.n_epochs = n_epochs
        self.offset = offset
        self.decay_start_epoch = decay_start_epoch
    
    def step(self, epoch):
        return 1.0 - max(0, epoch + self.offset - self.decay_start_epoch) / (self.n_epochs - self.decay_start_epoch)


def weights_init(m):
    """Initialize weights"""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm2d') != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)


def train_epoch(model, dataloader_A, dataloader_B, criterion_GAN, criterion_cycle, criterion_identity,
                optimizer_G, optimizer_D_A, optimizer_D_B, device, epoch, lambda_cyc=10.0, lambda_id=0.5):
    """Train for one epoch"""
    model.train()
    
    # Make iterators
    iter_A = iter(dataloader_A)
    iter_B = iter(dataloader_B)
    
    batch_idx = 0
    running_loss_G = 0.0
    running_loss_D = 0.0
    
    # Get min length to iterate together
    min_len = min(len(dataloader_A), len(dataloader_B))
    
    for i in range(min_len):
        try:
            real_A = next(iter_A).to(device)
            real_B = next(iter_B).to(device)
        except StopIteration:
            iter_A = iter(dataloader_A)
            iter_B = iter(dataloader_B)
            real_A = next(iter_A).to(device)
            real_B = next(iter_B).to(device)
        
        batch_size = real_A.size(0)
        target_real = Variable(torch.ones(batch_size, 1, 16, 16, device=device), requires_grad=False)
        target_fake = Variable(torch.zeros(batch_size, 1, 16, 16, device=device), requires_grad=False)
        
        # ========== Train Generators ==========
        model.G_AB.zero_grad()
        model.G_BA.zero_grad()
        
        # Identity loss
        loss_id_A = criterion_identity(model.G_BA(real_A), real_A)
        loss_id_B = criterion_identity(model.G_AB(real_B), real_B)
        loss_identity = (loss_id_A + loss_id_B) / 2
        
        # GAN loss
        fake_B = model.G_AB(real_A)
        pred_fake_B = model.D_B(fake_B)
        loss_GAN_AB = criterion_GAN(pred_fake_B, True)
        
        fake_A = model.G_BA(real_B)
        pred_fake_A = model.D_A(fake_A)
        loss_GAN_BA = criterion_GAN(pred_fake_A, True)
        loss_GAN = (loss_GAN_AB + loss_GAN_BA) / 2
        
        # Cycle loss
        rec_A = model.G_BA(fake_B)
        loss_cycle_A = criterion_cycle(rec_A, real_A)
        
        rec_B = model.G_AB(fake_A)
        loss_cycle_B = criterion_cycle(rec_B, real_B)
        loss_cycle = (loss_cycle_A + loss_cycle_B) / 2
        
        # Total generator loss
        loss_G = loss_GAN + lambda_cyc * loss_cycle + lambda_id * loss_identity
        
        loss_G.backward()
        optimizer_G.step()
        
        # ========== Train Discriminator A ==========
        model.D_A.zero_grad()
        
        pred_real_A = model.D_A(real_A)
        loss_D_real_A = criterion_GAN(pred_real_A, True)
        
        pred_fake_A = model.D_A(fake_A.detach())
        loss_D_fake_A = criterion_GAN(pred_fake_A, False)
        
        loss_D_A = (loss_D_real_A + loss_D_fake_A) * 0.5
        loss_D_A.backward()
        optimizer_D_A.step()
        
        # ========== Train Discriminator B ==========
        model.D_B.zero_grad()
        
        pred_real_B = model.D_B(real_B)
        loss_D_real_B = criterion_GAN(pred_real_B, True)
        
        pred_fake_B = model.D_B(fake_B.detach())
        loss_D_fake_B = criterion_GAN(pred_fake_B, False)
        
        loss_D_B = (loss_D_real_B + loss_D_fake_B) * 0.5
        loss_D_B.backward()
        optimizer_D_B.step()
        
        running_loss_G += loss_G.item()
        running_loss_D += (loss_D_A.item() + loss_D_B.item()) / 2
        
        batch_idx += 1
        
        if (i + 1) % 100 == 0:
            print(f'  Batch [{i+1}/{min_len}], Loss_G: {loss_G.item():.4f}, Loss_D: {(loss_D_A.item() + loss_D_B.item())/2:.4f}')
    
    avg_loss_G = running_loss_G / batch_idx
    avg_loss_D = running_loss_D / batch_idx
    
    return avg_loss_G, avg_loss_D


def save_checkpoint(model, optimizer_G, optimizer_D_A, optimizer_D_B, epoch, losses, checkpoint_dir, is_best=False):
    """Save model checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'G_AB_state_dict': model.G_AB.state_dict(),
        'G_BA_state_dict': model.G_BA.state_dict(),
        'D_A_state_dict': model.D_A.state_dict(),
        'D_B_state_dict': model.D_B.state_dict(),
        'optimizer_G_state_dict': optimizer_G.state_dict(),
        'optimizer_D_A_state_dict': optimizer_D_A.state_dict(),
        'optimizer_D_B_state_dict': optimizer_D_B.state_dict(),
        'losses': losses
    }
    
    # Save latest checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    
    # Save epoch checkpoint
    epoch_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
    torch.save(checkpoint, epoch_path)
    
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'checkpoint_best.pth')
        torch.save(checkpoint, best_path)
    
    print(f'Checkpoint saved: {epoch_path}')


def load_checkpoint(model, optimizer_G, optimizer_D_A, optimizer_D_B, checkpoint_path, device):
    """Load model checkpoint"""
    if not os.path.exists(checkpoint_path):
        return 0
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.G_AB.load_state_dict(checkpoint['G_AB_state_dict'])
    model.G_BA.load_state_dict(checkpoint['G_BA_state_dict'])
    model.D_A.load_state_dict(checkpoint['D_A_state_dict'])
    model.D_B.load_state_dict(checkpoint['D_B_state_dict'])
    optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
    optimizer_D_A.load_state_dict(checkpoint['optimizer_D_A_state_dict'])
    optimizer_D_B.load_state_dict(checkpoint['optimizer_D_B_state_dict'])
    
    epoch = checkpoint['epoch']
    losses = checkpoint.get('losses', [])
    
    print(f'Checkpoint loaded: {checkpoint_path}, Resuming from epoch {epoch}')
    return epoch, losses


def main():
    parser = argparse.ArgumentParser(description='Train CycleGAN')
    parser.add_argument('--data_root', type=str, default='../datasets/person-face-sketches',
                        help='Path to dataset root directory')
    parser.add_argument('--checkpoint_dir', type=str, default='../checkpoints/cyclegan',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0002,
                        help='Learning rate')
    parser.add_argument('--beta1', type=float, default=0.5,
                        help='Beta1 for Adam optimizer')
    parser.add_argument('--lambda_cyc', type=float, default=10.0,
                        help='Weight for cycle loss')
    parser.add_argument('--lambda_id', type=float, default=0.5,
                        help='Weight for identity loss')
    parser.add_argument('--image_size', type=int, default=256,
                        help='Image size')
    parser.add_argument('--download_dataset', action='store_true',
                        help='Download dataset using Kaggle CLI')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Download dataset if requested
    if args.download_dataset:
        print("Downloading dataset...")
        download_kaggle_dataset('almightyj/person-face-sketches', args.data_root)
    
    # Create data loaders
    print("Loading datasets...")
    dataloader_A_train, dataloader_B_train, dataloader_A_test, dataloader_B_test = get_data_loaders(
        args.data_root, batch_size=args.batch_size, image_size=args.image_size
    )
    print(f"Dataset A (faces): {len(dataloader_A_train.dataset)} train images")
    print(f"Dataset B (sketches): {len(dataloader_B_train.dataset)} train images")
    
    # Initialize model
    model = CycleGAN().to(device)
    model.apply(weights_init)
    
    # Loss functions
    criterion_GAN = GANLoss().to(device)
    criterion_cycle = nn.L1Loss()
    criterion_identity = nn.L1Loss()
    
    # Optimizers
    optimizer_G = optim.Adam(
        list(model.G_AB.parameters()) + list(model.G_BA.parameters()),
        lr=args.lr, betas=(args.beta1, 0.999)
    )
    optimizer_D_A = optim.Adam(model.D_A.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizer_D_B = optim.Adam(model.D_B.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    
    # Learning rate scheduler
    scheduler_G = optim.lr_scheduler.LambdaLR(
        optimizer_G, lr_lambda=LambdaLR(args.epochs, 0, args.epochs // 2).step
    )
    scheduler_D_A = optim.lr_scheduler.LambdaLR(
        optimizer_D_A, lr_lambda=LambdaLR(args.epochs, 0, args.epochs // 2).step
    )
    scheduler_D_B = optim.lr_scheduler.LambdaLR(
        optimizer_D_B, lr_lambda=LambdaLR(args.epochs, 0, args.epochs // 2).step
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    losses_history = []
    if args.resume:
        start_epoch, losses_history = load_checkpoint(
            model, optimizer_G, optimizer_D_A, optimizer_D_B, args.resume, device
        )
    
    # Training loop
    print(f"Starting training from epoch {start_epoch}...")
    for epoch in range(start_epoch, args.epochs):
        print(f'\nEpoch [{epoch+1}/{args.epochs}]')
        
        loss_G, loss_D = train_epoch(
            model, dataloader_A_train, dataloader_B_train,
            criterion_GAN, criterion_cycle, criterion_identity,
            optimizer_G, optimizer_D_A, optimizer_D_B, device, epoch,
            args.lambda_cyc, args.lambda_id
        )
        
        losses_history.append({'epoch': epoch, 'loss_G': loss_G, 'loss_D': loss_D})
        
        # Update learning rates
        scheduler_G.step()
        scheduler_D_A.step()
        scheduler_D_B.step()
        
        print(f'Epoch [{epoch+1}/{args.epochs}] - Loss_G: {loss_G:.4f}, Loss_D: {loss_D:.4f}')
        
        # Save checkpoint every epoch
        save_checkpoint(
            model, optimizer_G, optimizer_D_A, optimizer_D_B,
            epoch + 1, losses_history, args.checkpoint_dir
        )
        
        # Save sample images
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                sample_A = next(iter(dataloader_A_test)).to(device)
                sample_B = next(iter(dataloader_B_test)).to(device)
                
                fake_B = model.G_AB(sample_A)
                fake_A = model.G_BA(sample_B)
                rec_A = model.G_BA(fake_B)
                rec_B = model.G_AB(fake_A)
                
                # Save images
                os.makedirs(os.path.join(args.checkpoint_dir, 'samples'), exist_ok=True)
                save_image(
                    torch.cat([sample_A, fake_B, rec_A, sample_B, fake_A, rec_B], dim=0),
                    os.path.join(args.checkpoint_dir, 'samples', f'sample_epoch_{epoch+1}.png'),
                    nrow=3
                )
    
    print("Training completed!")


if __name__ == '__main__':
    main()
