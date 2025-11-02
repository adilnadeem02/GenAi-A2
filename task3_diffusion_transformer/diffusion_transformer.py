"""
Diffusion Transformer (DiT/SiT) Implementation
Scalable Image Transformer for Diffusion Models
Based on "Representation Entanglement for Generation" paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PatchEmbedding(nn.Module):
    """Convert image patches to embeddings"""
    
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=768):
        super(PatchEmbedding, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H//patch_size, W//patch_size)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class TimestepEmbedding(nn.Module):
    """Sinusoidal positional embedding for timesteps"""
    
    def __init__(self, dim):
        super(TimestepEmbedding, self).__init__()
        self.dim = dim
    
    def forward(self, timesteps):
        """
        Create sinusoidal timestep embeddings
        timesteps: (B,)
        """
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class AdaptiveLayerNorm(nn.Module):
    """Adaptive Layer Norm with timestep conditioning"""
    
    def __init__(self, embed_dim, condition_dim):
        super(AdaptiveLayerNorm, self).__init__()
        self.embed_dim = embed_dim
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        
        # Affine transformation from condition
        self.condition_proj = nn.Linear(condition_dim, embed_dim * 2)
    
    def forward(self, x, condition):
        """
        x: (B, N, embed_dim)
        condition: (B, condition_dim) -> timestep embedding
        """
        # Compute affine parameters from condition
        scale_shift = self.condition_proj(condition)  # (B, embed_dim * 2)
        scale, shift = scale_shift.chunk(2, dim=-1)  # Each: (B, embed_dim)
        scale = scale.unsqueeze(1)  # (B, 1, embed_dim)
        shift = shift.unsqueeze(1)  # (B, 1, embed_dim)
        
        # Apply normalization
        x = self.norm(x)
        
        # Apply adaptive scaling and shifting
        x = x * (1 + scale) + shift
        
        return x


class TransformerBlock(nn.Module):
    """Transformer block with adaptive layer norm"""
    
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, condition_dim=512):
        super(TransformerBlock, self).__init__()
        self.norm1 = AdaptiveLayerNorm(embed_dim, condition_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = AdaptiveLayerNorm(embed_dim, condition_dim)
        
        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embed_dim)
        )
    
    def forward(self, x, condition):
        # Self-attention
        x_norm = self.norm1(x, condition)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # MLP
        x_norm = self.norm2(x, condition)
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out
        
        return x


class DiffusionTransformer(nn.Module):
    """
    Diffusion Transformer (DiT/SiT) Model
    Uses Vision Transformer backbone for denoising
    """
    
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4.0, condition_dim=512):
        super(DiffusionTransformer, self).__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        
        # Learnable positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        
        # Timestep embedding
        self.timestep_embed = TimestepEmbedding(condition_dim)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, condition_dim)
            for _ in range(depth)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)
        
        # Output projection
        self.head = nn.Linear(embed_dim, patch_size * patch_size * in_channels)
        self.patch_size = patch_size
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
    
    def forward(self, x, timesteps):
        """
        Forward pass
        x: (B, C, H, W) - noisy image
        timesteps: (B,) - timestep indices
        """
        B, C, H, W = x.shape
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Add positional embedding
        x = x + self.pos_embed
        
        # Timestep embedding
        t_emb = self.timestep_embed(timesteps)  # (B, condition_dim)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, t_emb)
        
        # Final normalization
        x = self.norm(x)
        
        # Output projection
        x = self.head(x)  # (B, num_patches, patch_size^2 * C)
        
        # Reshape to image
        P = self.patch_size
        x = x.reshape(B, H // P, W // P, P, P, C)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.reshape(B, C, H, W)
        
        return x


class SiT_Small(DiffusionTransformer):
    """Small SiT model"""
    def __init__(self, img_size=32, patch_size=4, in_channels=3):
        super(SiT_Small, self).__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=384,
            depth=12,
            num_heads=6,
            mlp_ratio=4.0,
            condition_dim=384
        )


class SiT_Medium(DiffusionTransformer):
    """Medium SiT model"""
    def __init__(self, img_size=32, patch_size=4, in_channels=3):
        super(SiT_Medium, self).__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=512,
            depth=24,
            num_heads=8,
            mlp_ratio=4.0,
            condition_dim=512
        )


class REGGuidance(nn.Module):
    """
    Representation Enhancement Guidance (REG)
    Improves sample quality and diversity
    """
    
    def __init__(self, model, guidance_scale=7.5):
        super(REGGuidance, self).__init__()
        self.model = model
        self.guidance_scale = guidance_scale
    
    def forward(self, x, timesteps):
        """
        Apply classifier-free guidance-like enhancement
        """
        # Standard prediction
        pred = self.model(x, timesteps)
        
        # Enhanced prediction with guidance
        if self.training:
            return pred
        
        # At inference, apply guidance
        # This is a simplified version - full REG is more complex
        enhanced_pred = pred * self.guidance_scale
        
        return enhanced_pred
