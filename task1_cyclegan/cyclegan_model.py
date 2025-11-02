"""
CycleGAN Model Implementation from Scratch
Based on the original CycleGAN paper: "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResNetBlock(nn.Module):
    """Residual block with instance normalization for CycleGAN generator"""
    
    def __init__(self, dim):
        super(ResNetBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            nn.InstanceNorm2d(dim, affine=False),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            nn.InstanceNorm2d(dim, affine=False)
        )
    
    def forward(self, x):
        return x + self.conv_block(x)


class Generator(nn.Module):
    """
    CycleGAN Generator with ResNet backbone
    Architecture: c7s1-64, d128, d256, R256 (x9), u128, u64, c7s1-3
    """
    
    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9):
        super(Generator, self).__init__()
        
        # Initial convolution block: c7s1-64
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
            nn.InstanceNorm2d(ngf, affine=False),
            nn.ReLU(inplace=True)
        ]
        
        # Downsampling: d128, d256
        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2 ** i
            model += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm2d(ngf * mult * 2, affine=False),
                nn.ReLU(inplace=True)
            ]
        
        # Residual blocks: R256 (x9)
        mult = 2 ** n_downsampling
        for i in range(n_blocks):
            model += [ResNetBlock(ngf * mult)]
        
        # Upsampling: u128, u64
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [
                nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(int(ngf * mult / 2), affine=False),
                nn.ReLU(inplace=True)
            ]
        
        # Output layer: c7s1-3
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh()
        ]
        
        self.model = nn.Sequential(*model)
    
    def forward(self, x):
        return self.model(x)


class Discriminator(nn.Module):
    """
    CycleGAN Discriminator (PatchGAN)
    Output: 70x70 PatchGAN (for 256x256 input images)
    """
    
    def __init__(self, input_nc=3, ndf=64, n_layers=3):
        super(Discriminator, self).__init__()
        
        # Build discriminator layers
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # Add intermediate layers
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ndf * nf_mult, affine=False),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        
        # Third layer (n_layers)
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * nf_mult, affine=False),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # Output layer: 70x70 PatchGAN
        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1)]
        
        self.model = nn.Sequential(*sequence)
    
    def forward(self, x):
        return self.model(x)


class CycleGAN(nn.Module):
    """
    Complete CycleGAN model with two generators and two discriminators
    G_AB: Real face -> Sketch
    G_BA: Sketch -> Real face
    D_A: Discriminator for real faces
    D_B: Discriminator for sketches
    """
    
    def __init__(self, input_nc=3, output_nc=3, ngf=64, ndf=64, n_blocks=9):
        super(CycleGAN, self).__init__()
        
        self.G_AB = Generator(input_nc, output_nc, ngf, n_blocks)  # Face -> Sketch
        self.G_BA = Generator(input_nc, output_nc, ngf, n_blocks)  # Sketch -> Face
        self.D_A = Discriminator(input_nc, ndf)  # Discriminator for real faces
        self.D_B = Discriminator(input_nc, ndf)  # Discriminator for sketches
    
    def forward(self, x_a, x_b):
        """
        Forward pass for training
        x_a: Real face images
        x_b: Sketch images
        """
        # Generate fake images
        fake_b = self.G_AB(x_a)  # Real face -> Fake sketch
        fake_a = self.G_BA(x_b)  # Sketch -> Fake face
        
        # Reconstruct images (cycle consistency)
        rec_a = self.G_BA(fake_b)  # Fake sketch -> Reconstructed face
        rec_b = self.G_AB(fake_a)  # Fake face -> Reconstructed sketch
        
        return fake_a, fake_b, rec_a, rec_b
    
    def generate_A_to_B(self, x_a):
        """Generate sketch from real face"""
        return self.G_AB(x_a)
    
    def generate_B_to_A(self, x_b):
        """Generate real face from sketch"""
        return self.G_BA(x_b)
