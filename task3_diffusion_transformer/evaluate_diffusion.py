"""
Evaluation script for Diffusion Transformer
Computes FID, Inception Score, and generates samples
"""

import torch
import torch.nn.functional as F
import argparse
import os
import numpy as np
from scipy import linalg
from torchvision.models import inception_v3
from diffusion_transformer import SiT_Small, SiT_Medium
from unet_baseline import UNet
from diffusion_process import DiffusionProcess
from utils import get_data_loaders, save_images


def get_inception_model(device):
    """Load Inception v3 model for IS and FID"""
    model = inception_v3(pretrained=True, transform_input=False)
    model.fc = torch.nn.Identity()  # Remove final classification layer
    model = model.to(device)
    model.eval()
    return model


def extract_features(model, images, device, batch_size=50):
    """Extract features from Inception model"""
    features = []
    
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size].to(device)
            # Resize to 299x299 for Inception
            batch = F.interpolate(batch, size=(299, 299), mode='bilinear', align_corners=False)
            feat = model(batch)
            features.append(feat.cpu().numpy())
    
    return np.concatenate(features, axis=0)


def calculate_fid(real_features, fake_features):
    """Calculate Frechet Inception Distance (FID)"""
    mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = fake_features.mean(axis=0), np.cov(fake_features, rowvar=False)
    
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid


def calculate_is(model, images, device, batch_size=50, splits=10):
    """Calculate Inception Score (IS)"""
    from torch.nn.functional import softmax
    
    preds = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size].to(device)
            batch = F.interpolate(batch, size=(299, 299), mode='bilinear', align_corners=False)
            pred = model(batch)
            # Get softmax predictions
            pred = softmax(pred, dim=1)
            preds.append(pred.cpu().numpy())
    
    preds = np.concatenate(preds, axis=0)
    
    # Calculate IS
    scores = []
    split_size = len(preds) // splits
    
    for i in range(splits):
        part = preds[i * split_size: (i + 1) * split_size]
        py = np.mean(part, axis=0)
        scores.append(np.exp(np.mean([np.sum(p * np.log(p / py)) for p in part])))
    
    return np.mean(scores), np.std(scores)


def evaluate(model, diffusion, test_loader, device, num_samples=1000, num_steps=50):
    """Evaluate model: generate samples and compute metrics"""
    print(f"Generating {num_samples} samples...")
    
    # Generate samples
    model.eval()
    generated_samples = []
    
    batch_size = 64
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in range(num_batches):
            current_batch_size = min(batch_size, num_samples - len(generated_samples))
            shape = (current_batch_size, 3, 32, 32)
            samples = diffusion.p_sample_loop(model, shape, device, num_steps=num_steps)
            
            # Denormalize from [-1, 1] to [0, 1]
            samples = (samples + 1.0) / 2.0
            samples = torch.clamp(samples, 0, 1)
            
            generated_samples.append(samples.cpu())
    
    generated_images = torch.cat(generated_samples, dim=0)[:num_samples]
    
    # Get real images
    real_images = []
    for images, _ in test_loader:
        # Denormalize
        images = (images + 1.0) / 2.0
        images = torch.clamp(images, 0, 1)
        real_images.append(images)
        if len(torch.cat(real_images, dim=0)) >= num_samples:
            break
    
    real_images = torch.cat(real_images, dim=0)[:num_samples]
    
    # Load Inception model
    print("Loading Inception model...")
    inception_model = get_inception_model(device)
    
    # Extract features
    print("Extracting features from real images...")
    real_features = extract_features(inception_model, real_images, device)
    
    print("Extracting features from generated images...")
    gen_features = extract_features(inception_model, generated_images, device)
    
    # Calculate FID
    print("Calculating FID...")
    fid = calculate_fid(real_features, gen_features)
    
    # Calculate IS (need full Inception model with classification)
    print("Calculating Inception Score...")
    inception_classifier = inception_v3(pretrained=True, transform_input=False).to(device)
    inception_classifier.eval()
    
    is_mean, is_std = calculate_is(inception_classifier, generated_images, device)
    
    return {
        'fid': fid,
        'is_mean': is_mean,
        'is_std': is_std,
        'generated_samples': generated_images,
        'real_samples': real_images
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate Diffusion Transformer')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--model_type', type=str, default='sit_small', 
                        choices=['sit_small', 'sit_medium', 'unet'],
                        help='Model type')
    parser.add_argument('--img_size', type=int, default=32,
                        help='Image size')
    parser.add_argument('--timesteps', type=int, default=1000,
                        help='Number of diffusion timesteps')
    parser.add_argument('--num_samples', type=int, default=1000,
                        help='Number of samples to generate for evaluation')
    parser.add_argument('--num_steps', type=int, default=50,
                        help='Number of sampling steps')
    parser.add_argument('--output_dir', type=str, default='../checkpoints/diffusion/evaluation',
                        help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Initialize diffusion
    diffusion = DiffusionProcess(timesteps=args.timesteps, beta_schedule='cosine')
    
    # Initialize model
    if args.model_type == 'sit_small':
        model = SiT_Small(img_size=args.img_size).to(device)
    elif args.model_type == 'sit_medium':
        model = SiT_Medium(img_size=args.img_size).to(device)
    elif args.model_type == 'unet':
        model = UNet().to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint_path}...")
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Checkpoint loaded (epoch {checkpoint['epoch']})")
    
    # Load test data
    _, test_loader = get_data_loaders(batch_size=64)
    
    # Evaluate
    results = evaluate(model, diffusion, test_loader, device, 
                     args.num_samples, args.num_steps)
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results:")
    print("="*50)
    print(f"FID: {results['fid']:.4f}")
    print(f"Inception Score: {results['is_mean']:.4f} ± {results['is_std']:.4f}")
    print("="*50)
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save sample images
    save_images(
        results['generated_samples'][:64],
        os.path.join(args.output_dir, 'generated_samples.png'),
        nrow=8
    )
    save_images(
        results['real_samples'][:64],
        os.path.join(args.output_dir, 'real_samples.png'),
        nrow=8
    )
    
    # Save metrics
    import json
    metrics = {
        'fid': float(results['fid']),
        'is_mean': float(results['is_mean']),
        'is_std': float(results['is_std'])
    }
    
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nResults saved to {args.output_dir}")


if __name__ == '__main__':
    main()
