"""
Utility functions for machine translation: data loading and preprocessing
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizer import BPETokenizer


class TranslationDataset(Dataset):
    """Dataset for parallel English-Urdu sentences"""
    
    def __init__(self, src_sentences, tgt_sentences, src_tokenizer, tgt_tokenizer, max_len=128):
        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.src_sentences)
    
    def __getitem__(self, idx):
        src_text = self.src_sentences[idx]
        tgt_text = self.tgt_sentences[idx]
        
        # Encode source
        src_ids = self.src_tokenizer.encode(src_text)
        src_ids = [self.src_tokenizer.token_to_id[self.src_tokenizer.start_token]] + src_ids + \
                  [self.src_tokenizer.token_to_id[self.src_tokenizer.end_token]]
        
        # Encode target (for input)
        tgt_input_ids = self.tgt_tokenizer.encode(tgt_text)
        tgt_input_ids = [self.tgt_tokenizer.token_to_id[self.tgt_tokenizer.start_token]] + tgt_input_ids
        
        # Encode target (for output)
        tgt_output_ids = self.tgt_tokenizer.encode(tgt_text)
        tgt_output_ids = tgt_output_ids + [self.tgt_tokenizer.token_to_id[self.tgt_tokenizer.end_token]]
        
        # Pad sequences
        src_ids = src_ids[:self.max_len]
        tgt_input_ids = tgt_input_ids[:self.max_len-1]
        tgt_output_ids = tgt_output_ids[:self.max_len-1]
        
        src_padding = self.max_len - len(src_ids)
        tgt_padding_input = self.max_len - len(tgt_input_ids)
        tgt_padding_output = self.max_len - len(tgt_output_ids)
        
        src_ids = src_ids + [self.src_tokenizer.token_to_id[self.src_tokenizer.pad_token]] * src_padding
        tgt_input_ids = tgt_input_ids + [self.tgt_tokenizer.token_to_id[self.tgt_tokenizer.pad_token]] * tgt_padding_input
        tgt_output_ids = tgt_output_ids + [self.tgt_tokenizer.token_to_id[self.tgt_tokenizer.pad_token]] * tgt_padding_output
        
        return {
            'src': torch.tensor(src_ids, dtype=torch.long),
            'tgt_input': torch.tensor(tgt_input_ids, dtype=torch.long),
            'tgt_output': torch.tensor(tgt_output_ids, dtype=torch.long)
        }


def load_parallel_corpus(data_path, src_col='english', tgt_col='urdu', max_samples=None):
    """Load parallel corpus from CSV or TSV file"""
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    elif data_path.endswith('.tsv'):
        df = pd.read_csv(data_path, sep='\t')
    else:
        raise ValueError("Unsupported file format. Use CSV or TSV.")
    
    src_sentences = df[src_col].astype(str).tolist()
    tgt_sentences = df[tgt_col].astype(str).tolist()
    
    # Filter empty sentences
    pairs = [(s, t) for s, t in zip(src_sentences, tgt_sentences) if s.strip() and t.strip()]
    src_sentences, tgt_sentences = zip(*pairs)
    
    if max_samples:
        src_sentences = src_sentences[:max_samples]
        tgt_sentences = tgt_sentences[:max_samples]
    
    return list(src_sentences), list(tgt_sentences)


def create_data_loaders(src_sentences, tgt_sentences, src_tokenizer, tgt_tokenizer,
                       batch_size=32, max_len=128, train_split=0.9, num_workers=2):
    """Create train and validation data loaders"""
    # Split data
    split_idx = int(len(src_sentences) * train_split)
    
    train_src = src_sentences[:split_idx]
    train_tgt = tgt_sentences[:split_idx]
    val_src = src_sentences[split_idx:]
    val_tgt = tgt_sentences[split_idx:]
    
    # Create datasets
    train_dataset = TranslationDataset(train_src, train_tgt, src_tokenizer, tgt_tokenizer, max_len)
    val_dataset = TranslationDataset(val_src, val_tgt, src_tokenizer, tgt_tokenizer, max_len)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader


def download_kaggle_dataset(dataset_name, output_dir):
    """Download dataset from Kaggle using kaggle CLI"""
    import subprocess
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        cmd = f'kaggle datasets download -d {dataset_name} -p {output_dir} --unzip'
        subprocess.run(cmd, shell=True, check=True)
        print(f"Dataset {dataset_name} downloaded successfully to {output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"Error downloading dataset: {e}")
        print("Make sure kaggle CLI is installed and configured:")
        print("  pip install kaggle")
        print("  Place kaggle.json in ~/.kaggle/ or set KAGGLE_CONFIG_DIR")
        raise
