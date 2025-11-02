"""
Evaluation script for Transformer translation model
Includes BLEU score calculation and example translations
"""

import torch
import argparse
import json
import os
from collections import Counter
import math
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
from transformer_model import Transformer
from tokenizer import BPETokenizer
from utils import load_parallel_corpus


def ngram_precision(candidate, reference, n):
    """Calculate n-gram precision"""
    candidate_ngrams = Counter(zip(*[candidate[i:] for i in range(n)]))
    reference_ngrams = Counter(zip(*[reference[i:] for i in range(n)]))
    
    matches = sum((candidate_ngrams & reference_ngrams).values())
    total = sum(candidate_ngrams.values())
    
    return matches / total if total > 0 else 0.0


def bleu_score(candidate, reference, max_n=4):
    """
    Calculate BLEU score manually
    candidate: list of tokens
    reference: list of tokens
    """
    # Brevity penalty
    if len(candidate) < len(reference):
        bp = math.exp(1 - len(reference) / len(candidate))
    else:
        bp = 1.0
    
    # Geometric mean of n-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        prec = ngram_precision(candidate, reference, n)
        if prec == 0:
            return 0.0
        precisions.append(prec)
    
    # Geometric mean
    geometric_mean = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    
    return bp * geometric_mean


def corpus_bleu(candidates, references, max_n=4):
    """Calculate corpus-level BLEU score"""
    scores = []
    for candidate, reference in zip(candidates, references):
        score = bleu_score(candidate, reference, max_n)
        scores.append(score)
    return sum(scores) / len(scores)


def translate_sentence(model, src_tokenizer, tgt_tokenizer, src_text, device, max_len=50):
    """Translate a single sentence"""
    model.eval()
    
    # Encode source
    src_ids = src_tokenizer.encode(src_text)
    src_ids = [src_tokenizer.token_to_id[src_tokenizer.start_token]] + src_ids + \
              [src_tokenizer.token_to_id[src_tokenizer.end_token]]
    
    # Pad to max_len
    if len(src_ids) < max_len:
        src_ids = src_ids + [src_tokenizer.token_to_id[src_tokenizer.pad_token]] * (max_len - len(src_ids))
    else:
        src_ids = src_ids[:max_len]
    
    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)
    
    # Generate translation
    start_token = tgt_tokenizer.token_to_id[tgt_tokenizer.start_token]
    end_token = tgt_tokenizer.token_to_id[tgt_tokenizer.end_token]
    
    translated_ids = model.generate(src_tensor, max_len=max_len, start_token=start_token, 
                                   end_token=end_token, device=device)
    
    # Decode
    translated_ids = translated_ids[0].cpu().tolist()
    translated_text = tgt_tokenizer.decode(translated_ids)
    
    return translated_text


def evaluate(model, src_tokenizer, tgt_tokenizer, src_sentences, tgt_sentences, device, max_samples=100):
    """Evaluate model on test set"""
    model.eval()
    
    # Limit samples for evaluation
    if max_samples:
        src_sentences = src_sentences[:max_samples]
        tgt_sentences = tgt_sentences[:max_samples]
    
    translations = []
    references = []
    
    print("Generating translations...")
    with torch.no_grad():
        for i, src_text in enumerate(src_sentences):
            if i % 10 == 0:
                print(f"  Processing {i+1}/{len(src_sentences)}")
            
            translated_text = translate_sentence(model, src_tokenizer, tgt_tokenizer, src_text, device)
            translations.append(translated_text)
            references.append(tgt_sentences[i])
    
    # Calculate BLEU scores
    print("\nCalculating BLEU scores...")
    
    # Tokenize for BLEU calculation
    translated_tokens = [word_tokenize(t.lower()) for t in translations]
    reference_tokens = [word_tokenize(r.lower()) for r in references]
    
    # Individual BLEU scores
    individual_scores = []
    for trans, ref in zip(translated_tokens, reference_tokens):
        score = bleu_score(trans, ref)
        individual_scores.append(score)
    
    # Corpus BLEU
    corpus_score = corpus_bleu(translated_tokens, reference_tokens)
    
    # Using NLTK for comparison (if available)
    try:
        smooth = SmoothingFunction().method1
        nltk_scores = [sentence_bleu([ref], trans, smoothing_function=smooth) 
                      for trans, ref in zip(translated_tokens, reference_tokens)]
        nltk_corpus_score = sum(nltk_scores) / len(nltk_scores)
        print(f"NLTK BLEU score (corpus): {nltk_corpus_score:.4f}")
    except:
        print("NLTK BLEU calculation not available")
    
    print(f"\nBLEU Score Results:")
    print(f"  Average BLEU: {sum(individual_scores) / len(individual_scores):.4f}")
    print(f"  Corpus BLEU: {corpus_score:.4f}")
    print(f"  Min BLEU: {min(individual_scores):.4f}")
    print(f"  Max BLEU: {max(individual_scores):.4f}")
    
    return translations, references, individual_scores, corpus_score


def print_examples(translations, references, src_sentences, num_examples=10):
    """Print example translations"""
    print(f"\n{'='*80}")
    print(f"Example Translations (showing {num_examples} examples):")
    print(f"{'='*80}\n")
    
    for i in range(min(num_examples, len(translations))):
        print(f"Example {i+1}:")
        print(f"  Source (EN): {src_sentences[i]}")
        print(f"  Reference (UR): {references[i]}")
        print(f"  Translation (UR): {translations[i]}")
        print()


def main():
    parser = argparse.ArgumentParser(description='Evaluate Transformer Translation Model')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--tokenizer_dir', type=str, default='../checkpoints/translation/tokenizers',
                        help='Directory containing tokenizers')
    parser.add_argument('--data_path', type=str,
                        help='Path to test data (if not provided, uses validation set)')
    parser.add_argument('--src_col', type=str, default='english',
                        help='Source column name')
    parser.add_argument('--tgt_col', type=str, default='urdu',
                        help='Target column name')
    parser.add_argument('--max_samples', type=int, default=100,
                        help='Maximum number of samples to evaluate')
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
    parser.add_argument('--num_examples', type=int, default=10,
                        help='Number of example translations to show')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load tokenizers
    print("Loading tokenizers...")
    src_tokenizer_path = os.path.join(args.tokenizer_dir, 'src_tokenizer.json')
    tgt_tokenizer_path = os.path.join(args.tokenizer_dir, 'tgt_tokenizer.json')
    
    src_tokenizer = BPETokenizer()
    tgt_tokenizer = BPETokenizer()
    src_tokenizer.load(src_tokenizer_path)
    tgt_tokenizer.load(tgt_tokenizer_path)
    
    # Load tokenizer info
    tokenizer_info_path = os.path.join(os.path.dirname(args.checkpoint_path), 'tokenizer_info.json')
    if os.path.exists(tokenizer_info_path):
        with open(tokenizer_info_path, 'r') as f:
            tokenizer_info = json.load(f)
        pad_idx = tokenizer_info['pad_idx']
    else:
        pad_idx = src_tokenizer.token_to_id[src_tokenizer.pad_token]
    
    # Initialize model
    src_vocab_size = len(src_tokenizer.vocab)
    tgt_vocab_size = len(tgt_tokenizer.vocab)
    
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
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint_path}...")
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Checkpoint loaded (epoch {checkpoint['epoch']})")
    
    # Load test data
    if args.data_path:
        print(f"Loading test data from {args.data_path}...")
        src_sentences, tgt_sentences = load_parallel_corpus(
            args.data_path, args.src_col, args.tgt_col
        )
    else:
        print("No test data provided. Using sample sentences for demonstration.")
        src_sentences = [
            "Hello, how are you?",
            "What is your name?",
            "I love learning new languages.",
            "The weather is beautiful today.",
            "Can you help me with this?"
        ]
        tgt_sentences = [
            "ہیلو، آپ کیسے ہیں؟",
            "آپ کا نام کیا ہے؟",
            "مجھے نئی زبانیں سیکھنا پسند ہے۔",
            "آج موسم خوبصورت ہے۔",
            "کیا آپ میری مدد کر سکتے ہیں؟"
        ]
    
    # Evaluate
    translations, references, scores, corpus_bleu = evaluate(
        model, src_tokenizer, tgt_tokenizer, src_sentences, tgt_sentences,
        device, args.max_samples
    )
    
    # Print examples
    print_examples(translations, references, src_sentences, args.num_examples)
    
    # Save results
    results = {
        'corpus_bleu': corpus_bleu,
        'average_bleu': sum(scores) / len(scores),
        'min_bleu': min(scores),
        'max_bleu': max(scores),
        'examples': [
            {
                'source': src,
                'reference': ref,
                'translation': trans
            }
            for src, ref, trans in zip(src_sentences[:args.num_examples],
                                      references[:args.num_examples],
                                      translations[:args.num_examples])
        ]
    }
    
    results_path = os.path.join(os.path.dirname(args.checkpoint_path), 'evaluation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
