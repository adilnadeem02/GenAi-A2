"""
Byte Pair Encoding (BPE) Tokenizer Implementation
For English and Urdu text preprocessing
"""

import re
import collections
from typing import List, Tuple, Dict
import json


class BPETokenizer:
    """Byte Pair Encoding tokenizer"""
    
    def __init__(self, vocab_size=30000, unk_token='<UNK>', pad_token='<PAD>',
                 start_token='<START>', end_token='<END>', special_tokens=None):
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.pad_token = pad_token
        self.start_token = start_token
        self.end_token = end_token
        
        # Special tokens
        if special_tokens is None:
            special_tokens = [pad_token, start_token, end_token, unk_token]
        self.special_tokens = special_tokens
        
        self.word_freqs = {}
        self.splits = {}
        self.merges = {}
        self.vocab = {}
        self.token_to_id = {}
        self.id_to_token = {}
    
    def get_word_freqs(self, corpus):
        """Count word frequencies in corpus"""
        word_freqs = collections.defaultdict(int)
        for sentence in corpus:
            words = self._whitespace_tokenize(sentence)
            for word in words:
                word_freqs[word] += 1
        return word_freqs
    
    def _whitespace_tokenize(self, text):
        """Basic whitespace tokenization"""
        # Split on whitespace and punctuation
        tokens = re.findall(r'\S+', text)
        return tokens
    
    def get_splits(self, word, word_freq):
        """Split word into characters"""
        splits = []
        for i, char in enumerate(word):
            if i == len(word) - 1:
                splits.append((char + '</w>', word_freq))
            else:
                splits.append((char, word_freq))
        return splits
    
    def compute_pair_freqs(self, splits):
        """Compute frequency of character pairs"""
        pair_freqs = collections.defaultdict(int)
        for word, freq in splits.items():
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_freqs[pair] += freq
        return pair_freqs
    
    def merge_pair(self, pair, splits):
        """Merge most frequent pair"""
        bigram = ' '.join(pair)
        new_splits = {}
        pattern = re.escape(' '.join(pair))
        
        for word in splits:
            new_word = re.sub(pattern, ''.join(pair), ' '.join(word))
            new_word = tuple(new_word.split())
            new_splits[new_word] = splits[word]
        
        return new_splits
    
    def train(self, corpus):
        """Train BPE tokenizer on corpus"""
        print("Training BPE tokenizer...")
        
        # Get word frequencies
        self.word_freqs = self.get_word_freqs(corpus)
        print(f"Found {len(self.word_freqs)} unique words")
        
        # Initialize splits
        self.splits = {
            tuple(word): freq
            for word, freq in self.word_freqs.items()
            for word in [self._get_word_chars(word)]
        }
        
        # Build vocabulary with special tokens
        num_merges = self.vocab_size - len(self.special_tokens)
        vocab = set(self.special_tokens)
        
        # Get initial vocabulary (all characters)
        for word in self.word_freqs.keys():
            for char in word:
                vocab.add(char)
        vocab.add('</w>')
        
        # Perform merges
        for i in range(num_merges):
            pair_freqs = self.compute_pair_freqs(self.splits)
            if not pair_freqs:
                break
            
            best_pair = max(pair_freqs, key=pair_freqs.get)
            self.splits = self.merge_pair(best_pair, self.splits)
            vocab.add(''.join(best_pair))
            
            if (i + 1) % 1000 == 0:
                print(f"  Merged {i + 1} pairs, vocabulary size: {len(vocab)}")
        
        # Build token mappings
        vocab_list = sorted(list(vocab))
        self.vocab = vocab_list
        self.token_to_id = {token: idx for idx, token in enumerate(vocab_list)}
        self.id_to_token = {idx: token for idx, token in enumerate(vocab_list)}
        
        print(f"Training complete. Vocabulary size: {len(self.vocab)}")
    
    def _get_word_chars(self, word):
        """Convert word to list of characters"""
        chars = []
        for char in word:
            if char == ' ':
                chars.append('</w>')
            else:
                chars.append(char)
        if '</w>' not in ''.join(chars):
            chars.append('</w>')
        return chars
    
    def _apply_bpe(self, word):
        """Apply BPE to a word"""
        if word in self.token_to_id:
            return [word]
        
        # Split into characters
        chars = list(word) + ['</w>']
        
        # Apply merges
        pairs = self._get_pairs(chars)
        if not pairs:
            return chars
        
        while True:
            bigram = min(pairs, key=lambda pair: self._get_pair_rank(pair, self.merges))
            if bigram not in self.merges:
                break
            
            first, second = bigram
            new_word = []
            i = 0
            while i < len(chars):
                try:
                    j = chars.index(first, i)
                    new_word.extend(chars[i:j])
                    i = j
                except:
                    new_word.extend(chars[i:])
                    break
                
                if i < len(chars) - 1 and chars[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(chars[i])
                    i += 1
            
            chars = new_word
            if len(chars) == 1:
                break
            else:
                pairs = self._get_pairs(chars)
        
        return chars
    
    def _get_pairs(self, word):
        """Get character pairs from word"""
        pairs = set()
        prev_char = word[0]
        for char in word[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs
    
    def _get_pair_rank(self, pair, merges):
        """Get rank of a pair in merges"""
        if pair in merges:
            return merges[pair]
        return float('inf')
    
    def encode(self, text):
        """Encode text to token IDs"""
        words = self._whitespace_tokenize(text)
        token_ids = []
        
        for word in words:
            tokens = self._apply_bpe(word)
            for token in tokens:
                if token in self.token_to_id:
                    token_ids.append(self.token_to_id[token])
                else:
                    token_ids.append(self.token_to_id[self.unk_token])
        
        return token_ids
    
    def decode(self, token_ids):
        """Decode token IDs to text"""
        tokens = []
        for token_id in token_ids:
            if token_id in self.id_to_token:
                token = self.id_to_token[token_id]
                tokens.append(token)
        
        text = ''.join(tokens)
        text = text.replace('</w>', ' ')
        return text.strip()
    
    def save(self, filepath):
        """Save tokenizer to file"""
        data = {
            'vocab_size': self.vocab_size,
            'vocab': self.vocab,
            'token_to_id': self.token_to_id,
            'id_to_token': {str(k): v for k, v in self.id_to_token.items()},
            'merges': {str(k): v for k, v in self.merges.items()},
            'special_tokens': self.special_tokens
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load(self, filepath):
        """Load tokenizer from file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.vocab_size = data['vocab_size']
        self.vocab = data['vocab']
        self.token_to_id = data['token_to_id']
        self.id_to_token = {int(k): v for k, v in data['id_to_token'].items()}
        self.merges = {eval(k): v for k, v in data['merges'].items()} if 'merges' in data else {}
        self.special_tokens = data['special_tokens']
