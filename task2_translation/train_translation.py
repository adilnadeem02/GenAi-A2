"""
Training script for Transformer-based English-to-Urdu translation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
import os
import argparse
from tqdm import tqdm
import json
from transformer_model import Transformer
from tokenizer import BPETokenizer
from utils import load_parallel_corpus, create_data_loaders, download_kaggle_dataset


def train_epoch(model, train_loader, criterion, optimizer, device, clip_value=1.0):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for batch in pbar:
        src = batch['src'].to(device)
        tgt_input = batch['tgt_input'].to(device)
        tgt_output = batch['tgt_output'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        output = model(src, tgt_input)
        
        # Reshape for loss calculation
        output = output.view(-1, output.size(-1))
        tgt_output = tgt_output.view(-1)
        
        # Calculate loss (ignore padding tokens)
        loss = criterion(output, tgt_output)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        clip_grad_norm_(model.parameters(), clip_value)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / num_batches


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validating'):
            src = batch['src'].to(device)
            tgt_input = batch['tgt_input'].to(device)
            tgt_output = batch['tgt_output'].to(device)
            
            output = model(src, tgt_input)
            output = output.view(-1, output.size(-1))
            tgt_output = tgt_output.view(-1)
            
            loss = criterion(output, tgt_output)
            total_loss += loss.item()
            num_batches += 1
    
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


def get_lr_scheduler(optimizer, d_model, warmup_steps=4000):
    """Learning rate scheduler with warmup"""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        return (warmup_steps / step) ** 0.5
    
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser(description='Train Transformer for English-Urdu Translation')
    parser.add_argument('--data_path', type=str, default='../datasets/english-urdu-parallel-corpus/parallel-corpus-for-english-urdu-language.csv',
                        help='Path to parallel corpus CSV/TSV file')
    parser.add_argument('--src_col', type=str, default='english',
                        help='Source column name')
    parser.add_argument('--tgt_col', type=str, default='urdu',
                        help='Target column name')
    parser.add_argument('--checkpoint_dir', type=str, default='../checkpoints/translation',
                        help='Directory to save checkpoints')
    parser.add_argument('--tokenizer_dir', type=str, default='../checkpoints/translation/tokenizers',
                        help='Directory to save/load tokenizers')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--d_model', type=int, default=512,
                        help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=6,
                        help='Number of encoder/decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048,
                        help='Feed-forward dimension')
    parser.add_argument('--max_len', type=int, default=128,
                        help='Maximum sequence length')
    parser.add_argument('--vocab_size', type=int, default=30000,
                        help='Vocabulary size for BPE')
    parser.add_argument('--clip_grad', type=float, default=1.0,
                        help='Gradient clipping value')
    parser.add_argument('--warmup_steps', type=int, default=4000,
                        help='Warmup steps for learning rate scheduler')
    parser.add_argument('--download_dataset', action='store_true',
                        help='Download dataset using Kaggle CLI')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to use')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Download dataset if requested
    if args.download_dataset:
        print("Downloading dataset...")
        download_kaggle_dataset('zainuddin123/parallel-corpus-for-english-urdu-language', 
                               os.path.dirname(args.data_path))
    
    # Load parallel corpus
    print("Loading parallel corpus...")
    src_sentences, tgt_sentences = load_parallel_corpus(
        args.data_path, args.src_col, args.tgt_col, args.max_samples
    )
    print(f"Loaded {len(src_sentences)} sentence pairs")
    
    # Train or load tokenizers
    os.makedirs(args.tokenizer_dir, exist_ok=True)
    src_tokenizer_path = os.path.join(args.tokenizer_dir, 'src_tokenizer.json')
    tgt_tokenizer_path = os.path.join(args.tokenizer_dir, 'tgt_tokenizer.json')
    
    if os.path.exists(src_tokenizer_path) and os.path.exists(tgt_tokenizer_path):
        print("Loading tokenizers...")
        src_tokenizer = BPETokenizer()
        tgt_tokenizer = BPETokenizer()
        src_tokenizer.load(src_tokenizer_path)
        tgt_tokenizer.load(tgt_tokenizer_path)
    else:
        print("Training tokenizers...")
        src_tokenizer = BPETokenizer(vocab_size=args.vocab_size)
        tgt_tokenizer = BPETokenizer(vocab_size=args.vocab_size)
        
        src_tokenizer.train(src_sentences)
        tgt_tokenizer.train(tgt_sentences)
        
        src_tokenizer.save(src_tokenizer_path)
        tgt_tokenizer.save(tgt_tokenizer_path)
        print("Tokenizers saved")
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        src_sentences, tgt_sentences, src_tokenizer, tgt_tokenizer,
        batch_size=args.batch_size, max_len=args.max_len
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Initialize model
    src_vocab_size = len(src_tokenizer.vocab)
    tgt_vocab_size = len(tgt_tokenizer.vocab)
    pad_idx = src_tokenizer.token_to_id[src_tokenizer.pad_token]
    
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        max_len=args.max_len,
        pad_idx=pad_idx
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss function (ignore padding)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    
    # Learning rate scheduler
    scheduler = get_lr_scheduler(optimizer, args.d_model, args.warmup_steps)
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    if args.resume:
        start_epoch, best_val_loss = load_checkpoint(model, optimizer, args.resume, device)
    
    # Training loop
    print(f"Starting training from epoch {start_epoch}...")
    for epoch in range(start_epoch, args.epochs):
        print(f'\nEpoch [{epoch+1}/{args.epochs}]')
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, args.clip_grad)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        print(f'Epoch [{epoch+1}/{args.epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}')
        
        # Save checkpoint
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        
        save_checkpoint(model, optimizer, epoch + 1, val_loss, args.checkpoint_dir, is_best)
        
        # Save tokenizers for inference
        tokenizer_info = {
            'src_tokenizer_path': src_tokenizer_path,
            'tgt_tokenizer_path': tgt_tokenizer_path,
            'pad_idx': pad_idx,
            'start_token': src_tokenizer.start_token,
            'end_token': src_tokenizer.end_token
        }
        with open(os.path.join(args.checkpoint_dir, 'tokenizer_info.json'), 'w') as f:
            json.dump(tokenizer_info, f, indent=2)
    
    print("Training completed!")


if __name__ == '__main__':
    main()
