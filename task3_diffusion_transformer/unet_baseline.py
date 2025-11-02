"""
U-Net Baseline for Diffusion Models
For comparison with Diffusion Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal timestep embeddings"""
    
    def __init__(self, dim):
        super(SinusoidalPositionEmbeddings, self).__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings


class Block(nn.Module):
    """Basic U-Net block"""
    
    def __init__(self, in_channels, out_channels, time_emb_dim, up=False):
        super(Block, self).__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        if up:
            self.conv1 = nn.Conv2d(2 * in_channels, out_channels, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_channels, out_channels, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
            self.transform = nn.Conv2d(out_channels, out_channels, 4, 2, 1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_channels)
        self.bnorm2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
    
    def forward(self, x, time_emb):
        # First conv
        h = self.bnorm1(self.relu(self.conv1(x)))
        # Time embedding
        time_emb = self.relu(self.time_mlp(time_emb))
        # Add time embedding (broadcast)
        h = h + time_emb[:, :, None, None]
        # Second conv
        h = self.bnorm2(self.relu(self.conv2(h)))
        # Down or Upsample
        return self.transform(h)


class UNet(nn.Module):
    """U-Net architecture for diffusion models"""
    
    def __init__(self, in_channels=3, out_channels=3, time_emb_dim=32):
        super(UNet, self).__init__()
        self.time_emb_dim = time_emb_dim
        
        # Time embeddings
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        # Initial projection
        self.conv0 = nn.Conv2d(in_channels, 64, 3, padding=1)
        
        # Downsampling
        self.down1 = Block(64, 128, time_emb_dim)
        self.down2 = Block(128, 256, time_emb_dim)
        self.down3 = Block(256, 512, time_emb_dim)
        
        # Bottleneck
        self.bot1 = nn.Conv2d(512, 1024, 3, padding=1)
        self.bot2 = nn.Conv2d(1024, 1024, 3, padding=1)
        self.bot3 = nn.Conv2d(1024, 512, 3, padding=1)
        
        # Upsampling
        self.up1 = Block(512, 256, time_emb_dim, up=True)
        self.up2 = Block(256, 128, time_emb_dim, up=True)
        self.up3 = Block(128, 64, time_emb_dim, up=True)
        
        # Output
        self.out = nn.Conv2d(64, out_channels, 1)
    
    def forward(self, x, timestep):
        # Time embedding
        t = self.time_mlp(timestep)
        
        # Initial conv
        x = self.conv0(x)
        
        # U-Net
        down1 = self.down1(x, t)  # (B, 128, 16, 16)
        down2 = self.down2(down1, t)  # (B, 256, 8, 8)
        down3 = self.down3(down2, t)  # (B, 512, 4, 4)
        
        # Bottleneck
        bot1 = F.relu(self.bot1(down3))
        bot2 = F.relu(self.bot2(bot1))
        bot3 = F.relu(self.bot3(bot2))
        
        # Upsampling with skip connections
        up1 = self.up1(torch.cat((bot3, down3), dim=1), t)
        up2 = self.up2(torch.cat((up1, down2), dim=1), t)
        up3 = self.up3(torch.cat((up2, down1), dim=1), t)
        
        # Output
        output = self.out(up3)
        
        return output
