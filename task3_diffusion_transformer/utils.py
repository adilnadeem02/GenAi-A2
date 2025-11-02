"""
Utility functions for Diffusion Transformer: data loading and visualization
"""

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
from PIL import Image


class CIFAR10Subset(Dataset):
    """CIFAR-10 dataset subset for cat and dog classes only"""
    
    def __init__(self, root='../datasets', train=True, download=True):
        # CIFAR-10 class indices: cat=3, dog=5
        self.cifar10 = datasets.CIFAR10(
            root=root, train=train, download=download,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize to [-1, 1]
            ])
        )
        
        # Filter for cat (3) and dog (5) classes
        self.target_classes = [3, 5]  # cat and dog
        indices = [i for i, (_, label) in enumerate(self.cifar10) if label in self.target_classes]
        self.dataset = Subset(self.cifar10, indices)
        
        print(f"CIFAR-10 Subset: {len(self.dataset)} images (classes: cat=3, dog=5)")
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        return image, label


def get_data_loaders(root='../datasets', batch_size=256, num_workers=4):
    """Create data loaders for CIFAR-10 subset"""
    train_dataset = CIFAR10Subset(root=root, train=True, download=True)
    test_dataset = CIFAR10Subset(root=root, train=False, download=True)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return train_loader, test_loader


def save_images(images, path, nrow=8):
    """Save tensor of images"""
    from torchvision.utils import save_image
    # Denormalize from [-1, 1] to [0, 1]
    images = (images + 1.0) / 2.0
    images = torch.clamp(images, 0, 1)
    save_image(images, path, nrow=nrow)


def tensor_to_image(tensor):
    """Convert tensor to PIL Image"""
    # Denormalize
    tensor = (tensor + 1.0) / 2.0
    tensor = torch.clamp(tensor, 0, 1)
    
    # Convert to numpy
    if tensor.dim() == 4:
        tensor = tensor[0]
    
    numpy_image = tensor.cpu().detach().permute(1, 2, 0).numpy()
    numpy_image = (numpy_image * 255).astype(np.uint8)
    
    return Image.fromarray(numpy_image)
