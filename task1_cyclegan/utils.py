"""
Utility functions for CycleGAN: data loading, transformations, and image processing
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


class FaceSketchDataset(Dataset):
    """Dataset class for Person Face Sketches dataset"""
    
    def __init__(self, root_dir, domain='A', transform=None):
        """
        Args:
            root_dir: Root directory containing 'faces' and 'sketches' folders
            domain: 'A' for real faces, 'B' for sketches
            transform: Optional transform to be applied on images
        """
        self.root_dir = root_dir
        self.domain = domain
        
        # Determine which folder to use
        if domain == 'A':
            self.image_dir = os.path.join(root_dir, 'faces')
        else:  # domain == 'B'
            self.image_dir = os.path.join(root_dir, 'sketches')
        
        # Get all image files
        self.image_files = []
        if os.path.exists(self.image_dir):
            for file in os.listdir(self.image_dir):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_files.append(os.path.join(self.image_dir, file))
        
        self.transform = transform
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image


def get_transforms(image_size=256, is_train=True):
    """Get data augmentation transforms"""
    if is_train:
        transform = transforms.Compose([
            transforms.Resize(int(image_size * 1.12)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    return transform


def get_data_loaders(data_root, batch_size=4, image_size=256, num_workers=2):
    """Create data loaders for both domains"""
    transform_train = get_transforms(image_size, is_train=True)
    transform_test = get_transforms(image_size, is_train=False)
    
    # Training datasets
    dataset_A_train = FaceSketchDataset(
        data_root, domain='A', transform=transform_train
    )
    dataset_B_train = FaceSketchDataset(
        data_root, domain='B', transform=transform_train
    )
    
    # Test datasets
    dataset_A_test = FaceSketchDataset(
        data_root, domain='A', transform=transform_test
    )
    dataset_B_test = FaceSketchDataset(
        data_root, domain='B', transform=transform_test
    )
    
    # Data loaders
    loader_A_train = DataLoader(
        dataset_A_train, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    loader_B_train = DataLoader(
        dataset_B_train, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    loader_A_test = DataLoader(
        dataset_A_test, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    loader_B_test = DataLoader(
        dataset_B_test, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return loader_A_train, loader_B_train, loader_A_test, loader_B_test


def save_image(tensor, path, nrow=8, normalize=True, value_range=(-1, 1)):
    """Save a tensor as an image"""
    from torchvision.utils import save_image as tv_save_image
    tv_save_image(tensor, path, nrow=nrow, normalize=normalize, value_range=value_range)


def tensor_to_image(tensor):
    """Convert tensor to PIL Image"""
    # Denormalize
    tensor = tensor * 0.5 + 0.5
    tensor = torch.clamp(tensor, 0, 1)
    
    # Convert to numpy
    if tensor.dim() == 4:
        tensor = tensor[0]  # Take first image
    
    numpy_image = tensor.cpu().detach().permute(1, 2, 0).numpy()
    numpy_image = (numpy_image * 255).astype(np.uint8)
    
    return Image.fromarray(numpy_image)


def is_sketch(image_tensor, threshold=0.3):
    """
    Simple heuristic to detect if an image is a sketch
    Based on edge density and variance
    """
    import torchvision.transforms.functional as F
    
    # Convert to grayscale
    if image_tensor.dim() == 4:
        image_tensor = image_tensor[0]
    
    gray = F.rgb_to_grayscale(image_tensor.unsqueeze(0)).squeeze(0)
    
    # Compute edge-like features (high frequency content)
    # Simple Sobel-like filter
    kernel = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    edges = F.conv2d(gray.unsqueeze(0).unsqueeze(0), kernel, padding=1)
    
    # Compute edge density
    edge_density = torch.mean(torch.abs(edges))
    
    # Sketches typically have higher edge density
    return edge_density.item() > threshold


def download_kaggle_dataset(dataset_name, output_dir):
    """
    Download dataset from Kaggle using kaggle CLI
    dataset_name: Format 'username/dataset-name'
    output_dir: Directory to save the dataset
    """
    import subprocess
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Download dataset
        cmd = f'kaggle datasets download -d {dataset_name} -p {output_dir} --unzip'
        subprocess.run(cmd, shell=True, check=True)
        print(f"Dataset {dataset_name} downloaded successfully to {output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"Error downloading dataset: {e}")
        print("Make sure kaggle CLI is installed and configured:")
        print("  pip install kaggle")
        print("  Place kaggle.json in ~/.kaggle/ or set KAGGLE_CONFIG_DIR")
        raise
