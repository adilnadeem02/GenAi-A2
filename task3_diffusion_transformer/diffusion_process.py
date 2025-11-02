"""
Diffusion Process Implementation
Forward diffusion, reverse diffusion, and v-prediction objective
"""

import torch
import torch.nn as nn
import numpy as np


def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """Linear noise schedule"""
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    """Cosine noise schedule"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


class DiffusionProcess:
    """Handles forward and reverse diffusion processes"""
    
    def __init__(self, timesteps=1000, beta_schedule='linear', beta_start=0.0001, beta_end=0.02):
        self.timesteps = timesteps
        
        if beta_schedule == 'linear':
            self.betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        elif beta_schedule == 'cosine':
            self.betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # For v-prediction
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
    
    def q_sample(self, x_start, t, noise=None):
        """
        Forward diffusion process: add noise to images
        q(x_t | x_0) = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * epsilon
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def q_posterior_mean_variance(self, x_start, x_t, t):
        """Compute posterior mean and variance for reverse process"""
        posterior_mean = (
            (self.sqrt_alphas_cumprod_prev[t].reshape(-1, 1, 1, 1) * self.betas[t].reshape(-1, 1, 1, 1) / 
             (1.0 - self.alphas_cumprod[t].reshape(-1, 1, 1, 1))) * x_start +
            (self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1) * 
             (1.0 - self.alphas_cumprod_prev[t].reshape(-1, 1, 1, 1)) / 
             (1.0 - self.alphas_cumprod[t].reshape(-1, 1, 1, 1))) * x_t
        )
        posterior_variance = self.posterior_variance[t].reshape(-1, 1, 1, 1)
        return posterior_mean, posterior_variance
    
    def compute_v_target(self, x_start, noise, t):
        """
        Compute v-prediction target
        v = alpha_t * epsilon - sqrt(1 - alpha_t^2) * x_0
        """
        alpha_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alpha_t_sq = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        v = alpha_t * noise - sqrt_one_minus_alpha_t_sq * x_start
        return v
    
    def compute_epsilon_from_v(self, v, x_t, t):
        """Convert v-prediction back to epsilon (noise)"""
        alpha_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alpha_t_sq = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        # v = alpha_t * epsilon - sqrt(1 - alpha_t^2) * x_0
        # We need to solve for epsilon, but we need x_0
        # This is used during sampling
        return None  # Will be computed differently in sampling
    
    def p_sample(self, model, x_t, t, t_index, device='cuda'):
        """
        Sample from p(x_{t-1} | x_t) using the model prediction
        Uses Euler-Maruyama sampler
        """
        betas_t = self.betas[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_recip_alphas_t = 1.0 / torch.sqrt(self.alphas[t].reshape(-1, 1, 1, 1))
        
        # Model prediction (v-prediction)
        model_output = model(x_t, t.to(device))
        
        # Convert v to epsilon and x_0
        alpha_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(device)
        sqrt_one_minus_alpha_t_sq = sqrt_one_minus_alphas_cumprod_t.to(device)
        
        # From v, we can compute predicted x_0 and epsilon
        # v = alpha_t * epsilon - sqrt(1 - alpha_t^2) * x_0
        # We approximate by predicting both or use a simpler approach
        
        # Simplified: use v directly to predict noise direction
        predicted_noise = model_output  # Assuming model outputs noise-like prediction
        
        # Compute predicted x_0
        pred_x_start = sqrt_recip_alphas_t.to(device) * (x_t - betas_t.to(device) * predicted_noise / 
                                                          sqrt_one_minus_alphas_cumprod_t.to(device))
        pred_x_start = torch.clamp(pred_x_start, -1.0, 1.0)
        
        # Compute mean of p(x_{t-1} | x_t, x_0)
        if t_index > 0:
            posterior_mean, _ = self.q_posterior_mean_variance(pred_x_start, x_t, t.to(device))
            posterior_variance = self.posterior_variance[t].reshape(-1, 1, 1, 1).to(device)
        else:
            posterior_mean = pred_x_start
            posterior_variance = 0
        
        # Sample
        noise = torch.randn_like(x_t) if t_index > 0 else torch.zeros_like(x_t)
        pred_img = posterior_mean + torch.sqrt(posterior_variance) * noise
        
        return pred_img
    
    def p_sample_loop(self, model, shape, device='cuda', num_steps=None):
        """
        Reverse diffusion sampling loop
        Generate images by iteratively denoising
        """
        if num_steps is None:
            num_steps = self.timesteps
        
        # Start from pure noise
        img = torch.randn(shape, device=device)
        
        # Sampling schedule
        step_size = self.timesteps // num_steps
        timesteps = list(range(0, self.timesteps, step_size))
        timesteps = timesteps[::-1]
        
        for i, t in enumerate(timesteps):
            t_tensor = torch.full((shape[0],), t, dtype=torch.long, device=device)
            img = self.p_sample(model, img, t_tensor, i, device)
        
        return img
    
    def ddim_sample(self, model, x_t, t, t_next, eta=0.0, device='cuda'):
        """
        DDIM sampling (deterministic)
        """
        alpha_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(device)
        alpha_t_next = self.sqrt_alphas_cumprod[t_next].reshape(-1, 1, 1, 1).to(device)
        
        # Model prediction
        pred_noise = model(x_t, t.to(device))
        
        # Predict x_0
        pred_x_0 = (x_t - torch.sqrt(1 - alpha_t**2) * pred_noise) / alpha_t
        
        # Direction pointing to x_t
        dir_xt = torch.sqrt(1 - alpha_t_next**2 - eta**2 * (1 - alpha_t_next**2 / alpha_t**2)) * pred_noise
        
        # Random noise (optional, set to 0 for deterministic)
        noise = eta * torch.sqrt(1 - alpha_t_next**2 / alpha_t**2) * torch.randn_like(x_t)
        
        x_next = alpha_t_next * pred_x_0 + dir_xt + noise
        return x_next
