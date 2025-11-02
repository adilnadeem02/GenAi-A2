# Generative AI Assignment 2 - Complete Implementation

This repository contains implementations of three major generative AI tasks:

1. **CycleGAN for Face-Sketch Translation**
2. **Transformer-based English-to-Urdu Translation**
3. **Diffusion Transformers (DiT/SiT) for Image Generation**

## Project Structure

```
genai_assignment2/
├── task1_cyclegan/
│   ├── cyclegan_model.py          # CycleGAN model architecture
│   ├── train_cyclegan.py          # Training script
│   ├── flask_app.py               # Flask UI for inference
│   ├── utils.py                   # Data loading, transformations
│   └── requirements.txt
├── task2_translation/
│   ├── transformer_model.py       # Transformer architecture from scratch
│   ├── train_translation.py      # Training script
│   ├── evaluate.py               # BLEU evaluation
│   ├── tokenizer.py              # BPE tokenization
│   ├── utils.py                  # Data preprocessing
│   └── requirements.txt
├── task3_diffusion_transformer/
│   ├── diffusion_transformer.py # DiT/SiT architecture
│   ├── unet_baseline.py          # U-Net baseline for comparison
│   ├── diffusion_process.py      # Forward/reverse diffusion
│   ├── train_diffusion.py        # Training script
│   ├── evaluate_diffusion.py     # FID, IS evaluation
│   ├── utils.py                  # Data loading, metrics
│   └── requirements.txt
├── datasets/                      # Dataset storage
├── checkpoints/                   # Saved model weights
└── README.md
```

## Setup

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- Kaggle API credentials (for dataset downloads)

### Installation

1. Clone or navigate to the project directory:
```bash
cd genai_assignment2
```

2. Install dependencies for each task:

**Task 1 - CycleGAN:**
```bash
cd task1_cyclegan
pip install -r requirements.txt
```

**Task 2 - Translation:**
```bash
cd task2_translation
pip install -r requirements.txt
python -m nltk.downloader punkt
```

**Task 3 - Diffusion Transformer:**
```bash
cd task3_diffusion_transformer
pip install -r requirements.txt
```

### Kaggle CLI Setup (for dataset downloads)

1. Install Kaggle CLI:
```bash
pip install kaggle
```

2. Set up credentials:
   - Download `kaggle.json` from your Kaggle account settings
   - Place it in `~/.kaggle/kaggle.json` (Linux/Mac) or `C:\Users\<username>\.kaggle\kaggle.json` (Windows)
   - Set permissions: `chmod 600 ~/.kaggle/kaggle.json`

## Task 1: CycleGAN for Face-Sketch Translation

### Dataset

The Person Face Sketches dataset will be automatically downloaded using Kaggle CLI.

**Dataset**: https://www.kaggle.com/datasets/almightyj/person-face-sketches

### Training

```bash
cd task1_cyclegan
python train_cyclegan.py \
    --data_root ../datasets/person-face-sketches \
    --checkpoint_dir ../checkpoints/cyclegan \
    --epochs 200 \
    --batch_size 4 \
    --download_dataset
```

**Resume training:**
```bash
python train_cyclegan.py \
    --resume ../checkpoints/cyclegan/checkpoint_epoch_50.pth \
    --data_root ../datasets/person-face-sketches \
    --checkpoint_dir ../checkpoints/cyclegan
```

### Flask UI

Start the web interface:
```bash
python flask_app.py
```

Then open your browser to `http://localhost:5000`

**Features:**
- Upload images or use camera input
- Automatic detection of sketch vs real face
- Real-time conversion
- Manual direction selection available

## Task 2: Transformer-based English-to-Urdu Translation

### Dataset

The parallel corpus dataset will be downloaded automatically using Kaggle CLI.

**Dataset**: https://www.kaggle.com/datasets/zainuddin123/parallel-corpus-for-english-urdu-language

### Training

```bash
cd task2_translation
python train_translation.py \
    --data_path ../datasets/english-urdu-parallel-corpus/parallel-corpus-for-english-urdu-language.csv \
    --checkpoint_dir ../checkpoints/translation \
    --epochs 50 \
    --batch_size 32 \
    --download_dataset
```

**Resume training:**
```bash
python train_translation.py \
    --resume ../checkpoints/translation/checkpoint_epoch_25.pth \
    --data_path ../datasets/english-urdu-parallel-corpus/parallel-corpus-for-english-urdu-language.csv \
    --checkpoint_dir ../checkpoints/translation
```

### Evaluation

Evaluate the trained model:
```bash
python evaluate.py \
    --checkpoint_path ../checkpoints/translation/checkpoint_best.pth \
    --tokenizer_dir ../checkpoints/translation/tokenizers \
    --max_samples 100
```

## Task 3: Diffusion Transformers (DiT/SiT)

### Dataset

CIFAR-10 subset (cat and dog classes) is automatically downloaded using torchvision.

### Training

**Train SiT Small:**
```bash
cd task3_diffusion_transformer
python train_diffusion.py \
    --model_type sit_small \
    --checkpoint_dir ../checkpoints/diffusion \
    --epochs 100 \
    --batch_size 256 \
    --lr 1e-4
```

**Train SiT Medium:**
```bash
python train_diffusion.py \
    --model_type sit_medium \
    --checkpoint_dir ../checkpoints/diffusion \
    --epochs 100 \
    --batch_size 256 \
    --lr 1e-4
```

**Train U-Net Baseline:**
```bash
python train_diffusion.py \
    --model_type unet \
    --checkpoint_dir ../checkpoints/diffusion \
    --epochs 100 \
    --batch_size 256 \
    --lr 1e-4
```

**Resume training:**
```bash
python train_diffusion.py \
    --model_type sit_small \
    --resume ../checkpoints/diffusion/sit_small/checkpoint_epoch_50.pth \
    --checkpoint_dir ../checkpoints/diffusion
```

### Evaluation

Evaluate trained models (compute FID and Inception Score):
```bash
python evaluate_diffusion.py \
    --checkpoint_path ../checkpoints/diffusion/sit_small/checkpoint_best.pth \
    --model_type sit_small \
    --num_samples 1000
```

## Model Architectures

### Task 1: CycleGAN
- **Generator**: ResNet-based with 9 residual blocks, 256x256 input/output
- **Discriminator**: 70x70 PatchGAN
- **Losses**: Cycle consistency, adversarial (LSGAN), identity

### Task 2: Transformer
- **Architecture**: Full Transformer from "Attention is All You Need"
- **Dimensions**: d_model=512, n_heads=8, n_layers=6, d_ff=2048
- **Tokenization**: BPE with 30K vocabulary
- **Optimization**: Adam with warmup and cosine decay

### Task 3: Diffusion Transformer
- **SiT Small**: embed_dim=384, depth=12, num_heads=6
- **SiT Medium**: embed_dim=512, depth=24, num_heads=8
- **Diffusion**: 1000 timesteps, cosine schedule, v-prediction objective
- **Sampling**: Euler-Maruyama sampler, 50 steps for inference

## Key Features

### All Tasks
- ✅ Models implemented from scratch using PyTorch
- ✅ Automatic checkpointing every epoch
- ✅ Resume training capability
- ✅ Comprehensive error handling
- ✅ Well-documented code with docstrings

### Task 1 Specific
- ✅ Flask web interface with upload/camera
- ✅ Automatic sketch vs face detection
- ✅ Real-time conversion

### Task 2 Specific
- ✅ BPE tokenization for both languages
- ✅ BLEU score evaluation
- ✅ Example translation generation

### Task 3 Specific
- ✅ Multiple model sizes (Small, Medium)
- ✅ U-Net baseline for comparison
- ✅ FID and Inception Score metrics
- ✅ Visual sample generation

## Checkpoints

Checkpoints are saved in the following structure:
```
checkpoints/
├── cyclegan/
│   ├── checkpoint_latest.pth
│   ├── checkpoint_epoch_*.pth
│   └── samples/
├── translation/
│   ├── checkpoint_latest.pth
│   ├── checkpoint_epoch_*.pth
│   ├── tokenizers/
│   └── evaluation_results.json
└── diffusion/
    ├── sit_small/
    │   ├── checkpoint_latest.pth
    │   └── samples/
    ├── sit_medium/
    └── unet/
```

## Notes

- **Training Time**: All models require significant training time. Use GPU acceleration when possible.
- **Memory**: Adjust batch sizes based on available GPU memory.
- **Dataset Size**: For testing, you can use `--max_samples` to limit dataset size in Task 2.
- **Sampling**: Diffusion models use fewer sampling steps (50) for faster generation during evaluation.

## Troubleshooting

### CUDA Out of Memory
- Reduce batch size
- Use gradient checkpointing (if implemented)
- Reduce image size or model dimensions

### Kaggle API Issues
- Verify `kaggle.json` is in correct location
- Check API credentials are valid
- Some datasets may require acceptance of terms on Kaggle

### Import Errors
- Ensure all dependencies are installed
- Check Python version (3.8+)
- Verify working directory is correct

## License

This implementation is for educational purposes as part of the Generative AI course assignment.

## References

1. CycleGAN: "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks" (Zhu et al., 2017)
2. Transformer: "Attention is All You Need" (Vaswani et al., 2017)
3. Diffusion Transformer: "Representation Entanglement for Generation: Training Diffusion Transformers Is Much Easier Than You Think"
4. DDPM: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
