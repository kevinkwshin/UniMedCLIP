# -*- coding: utf-8 -*-
"""
CLIP-style contrastive learning for N-dimensional medical signals.

Supports multiple data modes:
- 1d: Time-series signals (e.g., ECG)
- 2d: 2D images
- 3d: 3D volumes

Signal encoders (encoder_type in config):
- 'vit': MONAI ViT (default)
- 'hiera': Hierarchical Vision Transformer

Text encoders: OpenCLIP, BiomedBERT, PubMedBERT, MedCPT, BGE-M3
Loss functions: CLIP (softmax) or SigLIP (sigmoid)

Usage: python train_clip.py config.yaml [--test] [--debug]
"""
import os
from collections import Counter
import re
import yaml
import nibabel as nib

# Fix OpenBLAS/NumPy threading issues BEFORE importing torch
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn

# Common utilities (DDP, Logger, etc.)
from utils import (
    setup_distributed, cleanup_distributed, wrap_model_ddp,
    create_dataloader, set_seed, get_device, get_model_base,
    Logger as BaseLogger, sync_across_processes, is_main_process
)
import pandas as pd
import numpy as np
import open_clip
from tqdm import tqdm
from datetime import datetime
import csv
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server

# MONAI imports
from monai.networks.nets import ViT as MonaiViT
from monai.transforms import (
    LoadImage, EnsureChannelFirst, Resize, ScaleIntensity, Compose,
    RandGaussianNoise, RandAdjustContrast, RandGaussianSmooth,
)

# Shared model components
from models import (
    load_mae_pretrained_weights,
    get_model_base as models_get_model_base,
    HieraEncoder,
    CustomViT,
)

# ============================================================================
# ========================== CONFIGURATION ===================================
# ============================================================================

class Config:
    """Configuration loaded from YAML. Usage: python train_clip.py config.yaml"""

    _defaults = {
        # Data
        'data_mode': '1d',  # '1d', '2d', '3d'
        'excel_file': '',
        'data_root': '',
        'text_column': 'text',
        'signal_path_column': 'path',
        'emr_column': None,  # EMR (초진기록) column for fusion (None to disable)
        'use_emr_fusion': False,  # Enable EMR + Signal fusion for CLIP
        'fusion_type': 'gated',  # Fusion method: 'gated', 'cross_attention', 'film'
        'input_size': [5000],
        'input_channels': 12,
        'norm_mode': 'zscore',
        'hu_min': 0,
        'hu_max': 120,

        # Signal encoder (MONAI ViT)
        'monai_patch_size': 25,
        'monai_embed_dim': 768,
        'monai_num_heads': 12,
        'monai_num_layers': 12,
        'monai_mlp_dim': 3072,

        # Text encoder
        'text_encoder_type': 'medcpt',  # 'biomedbert', 'pubmedbert', 'medcpt', 'bge-m3'
        'text_encoder_configs': {
            'biomedbert': {'model_name': 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext', 'embed_dim': 768, 'max_length': 512, 'pooling': 'cls'},
            'pubmedbert': {'model_name': 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract', 'embed_dim': 768, 'max_length': 512, 'pooling': 'cls'},
            'medcpt': {'model_name': 'ncbi/MedCPT-Article-Encoder', 'embed_dim': 768, 'max_length': 512, 'pooling': 'cls'},
            'bge-m3': {'model_name': 'BAAI/bge-m3', 'embed_dim': 1024, 'max_length': 8192, 'pooling': 'cls'},
        },
        'embed_dim': 512,

        # Training
        'seed': 42,
        'epochs': 50,
        'batch_size': 128,
        'warmup_epochs': 2,
        'grad_clip': 1.0,
        'weight_decay': 0.01,
        'use_amp': True,
        'num_workers': 4,

        # Learning rates
        'lr_projection': 1e-4,
        'lr_text_encoder': 1e-4,
        'lr_signal_encoder': 1e-4,

        # Freeze settings
        'freeze_text_encoder': True,
        'freeze_signal_encoder': False,
        'use_pretrained_signal_encoder': True,
        'freeze_text_projection_after': 10,  # Freeze text projection after N epochs (0=never)

        # SWA (Stochastic Weight Averaging)
        'use_swa': False,
        'swa_start_ratio': 0.75,  # Start SWA at 75% of training
        'swa_lr': 5e-5,

        # Loss
        'loss_type': 'clip',
        'siglip_bias': -10.0,

        # Augmentation
        'use_augmentation': True,
        'aug_noise_prob': 0.3,
        'aug_noise_std': 0.05,
        'aug_contrast_prob': 0.0,
        'aug_smooth_prob': 0.0,
        'use_text_augmentation': True,
        'text_aug_prob': 0.3,
        'text_aug_aeda_prob': 0.34,  # ~1/3 each for AEDA, shuffle, dropout
        'text_aug_aeda_ratio': 0.1,
        'text_aug_sent_drop_prob': 0.3,
        'text_aug_shuffle_prob': 0.33,  # Sentence shuffle probability

        # Logging
        'log_every_n_steps': 1000,
        'eval_every_n_epochs': 2,
        'compute_retrieval_every_n_epochs': 2,
        'save_tsne_every_n_epochs': 1,
        'tsne_num_samples': 500,
        'tsne_perplexity': 30,
        'class_column': None,  # Column name for class labels in t-SNE visualization
        'log_similarity_stats': True,
        'log_feature_variance': True,
        'log_gradient_norms': True,
        'save_metrics_csv': True,
        'eda_image_samples': 5,
        'log_file': 'training_log.txt',
        'metrics_csv': 'training_metrics.csv',

        # OpenCLIP (for 2d mode)
        'clip_model_name': 'ViT-B-16',
        'clip_pretrained': 'laion2b_s34b_b88k',

        # Encoder type (for 1d/2d/3d modes)
        'encoder_type': 'vit',  # 'vit' or 'hiera'

        # Debug
        'debug_mode': False,
        'debug_data_fraction': 0.1,

        # Resume
        'resume_checkpoint': None,

        # Curriculum Learning
        'curriculum_temperature': False,
        'curriculum_temp_start': 0.2,
        'curriculum_temp_end': 0.07,
        'curriculum_text_aug': False,
        'curriculum_aug_start': 0.0,
        'curriculum_aug_end': 0.5,
        'curriculum_easy_to_hard': False,
        'curriculum_sample_start': 0.3,
        'curriculum_sample_end': 1.0,
    }

    def __init__(self):
        for key, value in self._defaults.items():
            setattr(self, key, value)
        self.output_dir = './logs/default'

    def load_from_yaml(self, yaml_path):
        """Load configuration from YAML file"""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f) or {}
        # Load all keys from YAML (not just those in _defaults)
        # This allows MAE settings to be passed through
        for key, value in yaml_config.items():
            setattr(self, key, value)
        # Set output_dir based on config name
        config_name = os.path.splitext(os.path.basename(yaml_path))[0]
        self.output_dir = os.path.join('logs', config_name)

    # Computed properties for convenience
    @property
    def text_encoder_output_dim(self):
        return self.embed_dim

    @property
    def openclip_model_name(self):
        return self.clip_model_name

    @property
    def target_depth(self):
        return self.input_size[0] if len(self.input_size) == 3 else 1

    @property
    def target_height(self):
        return self.input_size[1] if len(self.input_size) == 3 else self.input_size[0]

    @property
    def target_width(self):
        return self.input_size[2] if len(self.input_size) == 3 else self.input_size[-1]

    @property
    def image_size(self):
        return self.input_size[1] if len(self.input_size) == 3 else self.input_size[0]

    @property
    def signal_length(self):
        return self.input_size[0] if len(self.input_size) == 1 else self.input_size[-1]

    def get_patch_size(self, spatial_dims):
        """Get patch_size as tuple for given spatial dimensions.

        Supports:
        - int: expanded to tuple (e.g., 16 -> (16,16,16) for 3D)
        - list/tuple: used directly if length matches spatial_dims

        Args:
            spatial_dims: 1, 2, or 3
        Returns:
            tuple of patch sizes
        """
        ps = self.monai_patch_size
        if isinstance(ps, (list, tuple)):
            if len(ps) == spatial_dims:
                return tuple(ps)
            elif len(ps) == 1:
                return tuple(ps * spatial_dims)
            else:
                raise ValueError(f"patch_size {ps} doesn't match spatial_dims={spatial_dims}")
        else:
            # int -> expand to tuple
            return tuple([ps] * spatial_dims)

cfg = Config()


class CurriculumScheduler:
    def __init__(self, start, end, epochs):
        self.start = start
        self.end = end
        self.epochs = max(1, epochs - 1)

    def get(self, epoch):
        p = min(1.0, epoch / self.epochs)
        return self.start + (self.end - self.start) * p


class CurriculumSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, text_column, seed=42):
        self.n = len(dataset)
        self.seed = seed
        self.epoch = 0
        self.ratio = 1.0
        lengths = [len(str(dataset.data.iloc[i][text_column])) for i in range(self.n)]
        self.sorted_idx = np.argsort(lengths)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def set_ratio(self, r):
        self.ratio = max(0.1, min(1.0, r))

    def __iter__(self):
        n_use = int(self.n * self.ratio)
        idx = self.sorted_idx[:n_use].copy()
        np.random.RandomState(self.seed + self.epoch).shuffle(idx)
        return iter(idx.tolist())

    def __len__(self):
        return int(self.n * self.ratio)


# ============================================================================
# ========================== LOGGER ==========================================
# ============================================================================

class Logger(BaseLogger):
    """Extended Logger for CLIP training with fresh start on each run."""

    def __init__(self, log_file, metrics_csv, rank=0):
        super().__init__(log_file, metrics_csv, rank)

        if rank == 0:
            # Overwrite log file (start fresh)
            with open(log_file, 'w') as f:
                f.write(f"{'='*80}\n")
                f.write(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"{'='*80}\n\n")

            # Also overwrite metrics CSV (start fresh)
            if metrics_csv and os.path.exists(metrics_csv):
                os.remove(metrics_csv)

    def log_metrics(self, epoch, metrics_dict):
        """Log metrics and save to CSV"""
        if self.rank == 0:
            metrics_dict['epoch'] = epoch
            metrics_dict['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            self.metrics_history.append(metrics_dict.copy())

            if cfg.save_metrics_csv and self.metrics_csv:
                file_exists = os.path.exists(self.metrics_csv)
                with open(self.metrics_csv, 'a', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=metrics_dict.keys())
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(metrics_dict)

# ============================================================================
# ========================== TEXT EDA ========================================
# ============================================================================

def run_text_eda(data, text_column, logger, tokenizer=None, context_length=77, sample_size=3000):
    """
    Run exploratory data analysis on text data before training.
    Shows statistics about token counts, vocabulary, and common terms.

    Args:
        data: DataFrame containing text data
        text_column: Name of the column containing text
        logger: Logger instance
        tokenizer: OpenCLIP tokenizer (if None, uses open_clip.get_tokenizer)
        context_length: Max context length for truncation analysis (default: 77)
    """
    logger.log("\n" + "="*80)
    logger.log("TEXT EDA (Exploratory Data Analysis)")
    logger.log("="*80)

    texts = data[text_column].dropna().astype(str).tolist()
    texts = texts[:sample_size]
    
    # Get tokenizer if not provided
    if tokenizer is None:
        tokenizer = open_clip.get_tokenizer(cfg.openclip_model_name)

    # Tokenize all texts and get token counts
    # Handle both OpenCLIP tokenizer and BioMedBERT tokenizer wrapper
    token_counts = []

    # Detect tokenizer type by calling it once
    sample_output = tokenizer([texts[0]])
    is_dict_tokenizer = isinstance(sample_output, dict)  # BioMedBERT returns dict

    for t in texts:
        output = tokenizer([t])
        if is_dict_tokenizer:
            # BioMedBERT tokenizer wrapper - returns dict with input_ids
            tokens = output['input_ids'][0]  # Shape: [max_length]
        else:
            # OpenCLIP tokenizer - returns tensor with shape [N, context_length]
            tokens = output[0]  # Shape: [context_length]
        # Count non-padding tokens (padding is 0)
        non_pad = (tokens != 0).sum().item()
        token_counts.append(non_pad)

    # Basic statistics
    text_lengths = [len(t) for t in texts]
    word_counts = [len(t.split()) for t in texts]

    logger.log(f"\n[Basic Statistics]")
    logger.log(f"  Total samples: {len(texts):,}")
    logger.log(f"  Character length - Min: {min(text_lengths)}, Max: {max(text_lengths)}, "
               f"Mean: {np.mean(text_lengths):.1f}, Median: {np.median(text_lengths):.1f}")
    logger.log(f"  Word count - Min: {min(word_counts)}, Max: {max(word_counts)}, "
               f"Mean: {np.mean(word_counts):.1f}, Median: {np.median(word_counts):.1f}")
    logger.log(f"  Token count - Min: {min(token_counts)}, Max: {max(token_counts)}, "
               f"Mean: {np.mean(token_counts):.1f}, Median: {np.median(token_counts):.1f}")

    # Token length distribution
    logger.log(f"\n[Token Length Distribution] (context_length={context_length})")
    bins = [0, 10, 20, 30, 50, 77, float('inf')]
    bin_labels = ['1-10', '11-20', '21-30', '31-50', '51-77', '77+ (truncated)']
    for i in range(len(bins)-1):
        count = sum(1 for l in token_counts if bins[i] < l <= bins[i+1])
        pct = count / len(texts) * 100
        bar = '█' * int(pct / 2)
        logger.log(f"  {bin_labels[i]:>16}: {count:>5} ({pct:>5.1f}%) {bar}")

    # Truncation warning
    truncated = sum(1 for l in token_counts if l >= context_length)
    if truncated > 0:
        logger.log(f"\n  ⚠ WARNING: {truncated:,} samples ({truncated/len(texts)*100:.1f}%) "
                   f"will be truncated at {context_length} tokens")

    # Vocabulary analysis
    all_words = []
    for t in texts:
        # Simple tokenization (Korean + English)
        words = re.findall(r'[가-힣]+|[a-zA-Z]+', t.lower())
        all_words.extend(words)

    word_freq = Counter(all_words)
    vocab_size = len(word_freq)

    logger.log(f"\n[Vocabulary Statistics]")
    logger.log(f"  Total tokens: {len(all_words):,}")
    logger.log(f"  Unique tokens (vocab size): {vocab_size:,}")
    logger.log(f"  Token/Sample ratio: {len(all_words)/len(texts):.1f}")

    # Top words
    logger.log(f"\n[Top 20 Most Frequent Words]")
    for word, count in word_freq.most_common(20):
        pct = count / len(all_words) * 100
        logger.log(f"  {word:>20}: {count:>6} ({pct:>5.2f}%)")

    # Check for potential issues
    logger.log(f"\n[Data Quality Check]")
    empty_count = sum(1 for t in texts if len(t.strip()) == 0)
    very_short = sum(1 for l in text_lengths if l < 10)
    very_long = sum(1 for l in text_lengths if l > 1000)

    logger.log(f"  Empty texts: {empty_count}")
    logger.log(f"  Very short (<10 chars): {very_short}")
    logger.log(f"  Very long (>1000 chars): {very_long}")

    # Sample texts (original only)
    logger.log(f"\n[Sample Texts (first 3)]")
    for i, t in enumerate(texts[:3]):
        preview = t[:200] + "..." if len(t) > 200 else t
        logger.log(f"  [{i+1}] {preview}")

    # Text Augmentation Preview (show original vs augmented)
    logger.log(f"\n[Text Augmentation Preview (10 samples)]")
    preview_aug = TextAugmentation(prob=1.0)  # Force augmentation for preview

    for i, t in enumerate(texts[:10]):
        if not t or len(t.strip()) == 0:
            continue

        # Get original preview
        original = t[:80] + "..." if len(t) > 80 else t

        # Apply augmentation and detect method used
        np.random.seed(i)  # Reproducible for preview
        rand = np.random.random()
        if rand < preview_aug.aeda_prob:
            method = "AEDA"
        elif rand < preview_aug.aeda_prob + preview_aug.sent_shuffle_prob:
            method = "Shuffle"
        else:
            method = "Dropout"

        np.random.seed(i)  # Reset seed to get same augmentation
        augmented = preview_aug(t)
        aug_preview = augmented[:80] + "..." if len(augmented) > 80 else augmented

        logger.log(f"  [{i+1}] Original:  {original}")
        logger.log(f"       Augmented: {aug_preview}")
        logger.log(f"       Method:    {method}")

    logger.log("")

def run_image_eda(data, logger, num_samples=10):
    """
    Run quick EDA on image data (sample a few images only).
    Returns True if images are accessible, False otherwise.
    """
    logger.log("\n" + "="*80)
    logger.log("IMAGE EDA (Exploratory Data Analysis)")
    logger.log("="*80)

    data_root = getattr(cfg, 'data_root', '') or ''
    path_column = getattr(cfg, 'signal_path_column', 'path')
    raw_paths = data[path_column].dropna().tolist()

    # Apply data_root to relative paths
    image_paths = []
    for p in raw_paths:
        if data_root and not os.path.isabs(p):
            image_paths.append(os.path.join(data_root, p))
        else:
            image_paths.append(p)

    logger.log(f"\n[Basic Statistics]")
    logger.log(f"  Total image paths: {len(image_paths):,}")
    if data_root:
        logger.log(f"  Data root: {data_root}")

    # Show sample paths to debug path issues
    logger.log(f"\n[Sample Paths (first 3)]")
    for i, p in enumerate(image_paths[:3]):
        exists = "EXISTS" if os.path.exists(p) else "NOT FOUND"
        logger.log(f"  [{i+1}] {p}")
        logger.log(f"       -> {exists}")

    # Check file existence (sample)
    sample_paths = image_paths[:min(100, len(image_paths))]
    exists_count = sum(1 for p in sample_paths if os.path.exists(p))
    exists_pct = exists_count / len(sample_paths) * 100 if sample_paths else 0
    logger.log(f"\n[File Existence Check]")
    logger.log(f"  Sampled: {len(sample_paths)} paths")
    logger.log(f"  Found: {exists_count}/{len(sample_paths)} ({exists_pct:.1f}%)")

    # CRITICAL WARNING if no files found
    if exists_count == 0:
        logger.log(f"\n{'!'*60}")
        logger.log(f"  CRITICAL WARNING: No image files found!")
        logger.log(f"  Training will use ZERO tensors for all images.")
        logger.log(f"  Please check your image paths in the data file.")
        logger.log(f"{'!'*60}")
        logger.log("\n" + "="*80 + "\n")
        return False

    # Load a few samples to check shape and value range
    logger.log(f"\n[Sample Image Analysis ({num_samples} samples)]")

    valid_samples = []
    for path in image_paths:
        if os.path.exists(path) and len(valid_samples) < num_samples:
            valid_samples.append(path)
        if len(valid_samples) >= num_samples:
            break

    shapes = []
    value_ranges = []

    for i, path in enumerate(valid_samples):
        try:
            # Use universal loader that supports all formats (nii, png, jpg, npy, etc.)
            img = load_image_universal(path)
            shape = img.shape
            vmin, vmax = img.min(), img.max()
            vmean = img.mean()

            shapes.append(shape)
            value_ranges.append((vmin, vmax))

            logger.log(f"  [{i+1}] {os.path.basename(path)}")
            logger.log(f"      Shape: {shape}, Dtype: {img.dtype}")
            logger.log(f"      Values: min={vmin:.1f}, max={vmax:.1f}, mean={vmean:.1f}")
        except Exception as e:
            logger.log(f"  [{i+1}] {os.path.basename(path)} - ERROR: {e}")

    # Summary
    if shapes:
        logger.log(f"\n[Shape Summary]")
        unique_shapes = list(set(shapes))
        for s in unique_shapes[:5]:
            count = shapes.count(s)
            logger.log(f"  {s}: {count} samples")

        logger.log(f"\n[Value Range Summary]")
        all_mins = [v[0] for v in value_ranges]
        all_maxs = [v[1] for v in value_ranges]
        logger.log(f"  Min values range: {min(all_mins):.1f} ~ {max(all_mins):.1f}")
        logger.log(f"  Max values range: {min(all_maxs):.1f} ~ {max(all_maxs):.1f}")

    logger.log("\n" + "="*80 + "\n")
    return True

# ============================================================================
# ========================== HELPER FUNCTIONS ================================
# ============================================================================

# setup_distributed, cleanup_distributed, set_seed are now imported from utils.py

def preprocess_text(text):
    """Clean medical text"""
    if not text or len(str(text).strip()) == 0:
        return "No significant findings"
    text = str(text).strip()
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    text = ' '.join(text.split())
    return text if text else "No significant findings"


class TextAugmentation:
    """
    Text augmentation for medical reports (train only).

    Methods:
    1. AEDA (An Easier Data Augmentation): Random punctuation insertion
       - Safe: preserves all original information
       - Reference: Karimi et al., 2021

    2. Sentence Dropout: Randomly drop sentences (keep at least one)
       - Safe for multi-sentence reports
       - Preserves key findings (keeps last sentence as it often contains conclusion)

    3. Sentence Shuffle: Randomly shuffle sentence order
       - Safe for medical reports (weak inter-sentence dependencies)
       - Reference: CXR-CLIP (Boecking et al., 2022)
    """

    # Punctuation marks for AEDA
    PUNCTUATION = ['.', ',', '!', '?', ';', ':']

    def __init__(self, prob=0.3, aeda_prob=0.34, aeda_ratio=0.1,
                 sent_drop_prob=0.3, sent_shuffle_prob=0.33):
        """
        Args:
            prob: Overall probability of applying augmentation
            aeda_prob: Probability of choosing AEDA
            aeda_ratio: AEDA - ratio of words to insert punctuation after
            sent_drop_prob: Sentence dropout - probability of dropping each sentence
            sent_shuffle_prob: Probability of choosing sentence shuffle

        Note: Method selection is ~1/3 each (aeda_prob=0.34, sent_shuffle_prob=0.33, dropout=remaining)
        """
        self.prob = prob
        self.aeda_prob = aeda_prob
        self.aeda_ratio = aeda_ratio
        self.sent_drop_prob = sent_drop_prob
        self.sent_shuffle_prob = sent_shuffle_prob

    def __call__(self, text):
        """Apply augmentation to text."""
        if not text or len(text.strip()) == 0:
            return text

        # Skip augmentation with probability (1 - prob)
        if np.random.random() > self.prob:
            return text

        # Choose augmentation method (~1/3 each)
        rand = np.random.random()
        if rand < self.aeda_prob:
            return self._aeda(text)
        elif rand < self.aeda_prob + self.sent_shuffle_prob:
            return self._sentence_shuffle(text)
        else:
            return self._sentence_dropout(text)

    def _aeda(self, text):
        """
        AEDA: An Easier Data Augmentation.
        Randomly insert punctuation marks into the text.
        This preserves all original information while adding noise.
        """
        words = text.split()
        if len(words) <= 1:
            return text

        # Calculate number of punctuation to insert
        n_insert = max(1, int(len(words) * self.aeda_ratio))

        # Random positions to insert punctuation (after word at position i)
        positions = np.random.choice(len(words) - 1, size=min(n_insert, len(words) - 1), replace=False)
        positions = sorted(positions, reverse=True)  # Insert from end to preserve indices

        for pos in positions:
            punct = np.random.choice(self.PUNCTUATION)
            words[pos] = words[pos] + punct

        return ' '.join(words)

    def _sentence_dropout(self, text):
        """
        Sentence Dropout: Randomly drop sentences from multi-sentence text.
        - Keeps at least one sentence
        - Always keeps the last sentence (often contains conclusion/impression)
        """
        # Split into sentences (handle common sentence endings)
        # Simple split on . ! ? followed by space or end
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())

        if len(sentences) <= 1:
            # Single sentence: apply AEDA instead
            return self._aeda(text)

        # Keep at least 1 sentence, always keep the last one
        kept_sentences = []
        for i, sent in enumerate(sentences[:-1]):  # Exclude last sentence from dropout
            if np.random.random() > self.sent_drop_prob:
                kept_sentences.append(sent)

        # Always keep the last sentence
        kept_sentences.append(sentences[-1])

        # If all sentences were dropped (except last), keep at least one more
        if len(kept_sentences) == 1 and len(sentences) > 1:
            # Keep a random sentence from the dropped ones
            idx = np.random.randint(0, len(sentences) - 1)
            kept_sentences.insert(0, sentences[idx])

        return ' '.join(kept_sentences)

    def _sentence_shuffle(self, text):
        """
        Sentence Shuffle: Randomly shuffle sentence order.
        - Preserves all information (no dropping)
        - Safe for medical reports where inter-sentence dependencies are weak
        - Reference: CXR-CLIP (Boecking et al., 2022)
        """
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())

        if len(sentences) <= 1:
            # Single sentence: apply AEDA instead
            return self._aeda(text)

        # Shuffle sentence order
        shuffled = sentences.copy()
        np.random.shuffle(shuffled)

        return ' '.join(shuffled)


def normalize_image(img, mode, hu_min, hu_max):
    """
    Normalize image according to specified mode.

    Args:
        img: numpy array (any shape)
        mode: 'hu' (HU windowing), 'minmax' (min-max to [0,1]),
              'minmax_clip' (clip 1-99 percentile then minmax), 'zscore' (z-score)
        hu_min, hu_max: HU window range (only for mode='hu')

    Returns:
        Normalized numpy array
    """
    if mode == 'hu':
        # HU windowing for CT images
        img = np.clip(img, hu_min, hu_max)
        img = (img - hu_min) / (hu_max - hu_min + 1e-8)
    elif mode == 'minmax':
        # Min-max normalization to [0, 1]
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img)
    elif mode == 'minmax_clip':
        # Clip to 1-99 percentile, then min-max normalization to [0, 1]
        p1, p99 = np.percentile(img, [1, 99])
        img = np.clip(img, p1, p99)
        if p99 > p1:
            img = (img - p1) / (p99 - p1)
        else:
            img = np.zeros_like(img)
    elif mode == 'zscore':
        # Z-score normalization (mean=0, std=1)
        mean, std = img.mean(), img.std()
        if std > 1e-8:
            img = (img - mean) / std
        else:
            img = img - mean
    else:
        raise ValueError(f"Unknown normalization mode: {mode}. Choose from 'hu', 'minmax', 'minmax_clip', 'zscore'")

    return img

# ============================================================================
# ========================== UNIFIED DATA LOADER =============================
# ============================================================================

# MONAI LoadImage handles: nii, nii.gz -> NibabelReader, png/jpg/bmp -> PILReader, npy/npz -> NumpyReader
_image_loader = LoadImage(image_only=True)

def load_image_universal(path):
    """
    Universal image loader using MONAI LoadImage.
    Supports: nii, nii.gz, png, jpg, bmp, npy, npz
    Returns numpy array.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")

    img = _image_loader(path)
    if isinstance(img, torch.Tensor):
        img = img.numpy()
    return np.array(img, dtype=np.float32)

def preprocess_3d_volume(img, target_depth=None, target_height=None, target_width=None):
    """
    Preprocess 3D volume for 3D encoders (3DINO, MONAI ViT).
    Input: (H, W, D) or (D, H, W) numpy array
    Output: (D, H, W) numpy array normalized according to cfg.norm_mode
    """
    # Use config defaults if not specified
    if target_depth is None:
        target_depth = cfg.target_depth
    if target_height is None:
        target_height = cfg.target_height
    if target_width is None:
        target_width = cfg.target_width

    # Ensure (D, H, W) format - NIfTI is typically (H, W, D)
    if img.ndim == 3:
        # Heuristic: if last dim is smaller, it's likely depth
        if img.shape[2] < img.shape[0] and img.shape[2] < img.shape[1]:
            img = np.transpose(img, (2, 0, 1))  # (H, W, D) -> (D, H, W)

    # Normalize according to cfg.norm_mode
    img = normalize_image(img, mode=cfg.norm_mode, hu_min=cfg.hu_min, hu_max=cfg.hu_max)

    # Resize depth
    current_depth = img.shape[0]
    if current_depth > target_depth:
        indices = np.linspace(0, current_depth - 1, target_depth).astype(int)
        img = img[indices]
    elif current_depth < target_depth:
        pad_width = target_depth - current_depth
        img = np.pad(img, ((0, pad_width), (0, 0), (0, 0)), mode='constant')

    # Resize H, W using torch interpolation
    img_tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    img_tensor = F.interpolate(img_tensor, size=(target_depth, target_height, target_width),
                               mode='trilinear', align_corners=False)
    return img_tensor.squeeze().numpy()  # (D, H, W)

def preprocess_2d_image(img, target_size=None):
    """
    Preprocess 2D image for CLIP visual encoder.
    Input: (H, W) or (H, W, C) or (C, H, W) numpy array
    Output: (3, H, W) tensor normalized according to cfg.norm_mode

    Args:
        img: numpy array
        target_size: int, tuple, or list. If None, uses cfg.input_size
    """
    # Use config default if not specified
    if target_size is None:
        # Get target size from config - handle 1D, 2D, and 3D input_size formats
        if len(cfg.input_size) == 3:
            # 3D format [D, H, W] - use H, W (skip depth)
            target_h, target_w = cfg.input_size[1], cfg.input_size[2]
        elif len(cfg.input_size) == 2:
            # 2D format [H, W]
            target_h, target_w = cfg.input_size[0], cfg.input_size[1]
        else:
            # 1D format [L] - use as square
            target_h = target_w = cfg.input_size[0]
    elif isinstance(target_size, (list, tuple)):
        if len(target_size) >= 2:
            target_h, target_w = target_size[-2], target_size[-1]  # Always use last 2
        else:
            target_h = target_w = target_size[0]
    else:
        # Scalar value
        target_h = target_w = int(target_size)

    # Handle different input formats
    if img.ndim == 2:
        # Grayscale (H, W)
        img = np.expand_dims(img, axis=0)  # (1, H, W)
    elif img.ndim == 3:
        if img.shape[0] in [1, 3, 4]:
            pass  # Already (C, H, W)
        else:
            img = np.transpose(img, (2, 0, 1))  # (H, W, C) -> (C, H, W)

    # Normalize according to cfg.norm_mode
    img = normalize_image(img, mode=cfg.norm_mode, hu_min=cfg.hu_min, hu_max=cfg.hu_max)

    # Resize to target size
    img_tensor = torch.from_numpy(img).float().unsqueeze(0)  # (1, C, H, W)
    img_tensor = F.interpolate(img_tensor, size=(target_h, target_w),
                               mode='bilinear', align_corners=False).squeeze(0)  # (C, H, W)

    # Ensure 3 channels
    if img_tensor.shape[0] == 1:
        img_tensor = img_tensor.repeat(3, 1, 1)
    elif img_tensor.shape[0] == 4:
        img_tensor = img_tensor[:3]  # Drop alpha channel

    return img_tensor

def preprocess_1d_signal(img, target_length=None):
    """
    Preprocess 1D time-series signal.
    Input: (L,), (C, L), or (L, C) numpy array from npy file
    Output: (C, L) tensor normalized according to cfg.norm_mode

    Shape handling:
    - (L,) -> (1, L) single channel
    - (C, L) where C <= 16 -> (C, L) multi-channel (e.g., 12-lead ECG)
    - (L, C) where C <= 16 -> transpose to (C, L)
    """
    # Use config default if not specified
    if target_length is None:
        target_length = cfg.signal_length

    if img.ndim == 1:
        img = np.expand_dims(img, axis=0)  # (1, L)
    elif img.ndim == 2:
        # Determine which axis is channels vs length
        # Assume channels <= 16 (e.g., 12-lead ECG) and length > 16
        if img.shape[0] <= 16 and img.shape[1] > 16:
            pass  # Already (C, L)
        elif img.shape[1] <= 16 and img.shape[0] > 16:
            img = img.T  # (L, C) -> (C, L)
        else:
            # Ambiguous case: use input_channels from config
            if img.shape[0] == cfg.input_channels:
                pass  # (C, L)
            elif img.shape[1] == cfg.input_channels:
                img = img.T  # (L, C) -> (C, L)
            else:
                # Default: assume first dim is channels if smaller
                if img.shape[0] < img.shape[1]:
                    pass
                else:
                    img = img.T

    # Normalize according to cfg.norm_mode
    img = normalize_image(img, mode=cfg.norm_mode, hu_min=cfg.hu_min, hu_max=cfg.hu_max)

    img_tensor = torch.from_numpy(img).float()

    # Resize length if specified
    if target_length is not None and img_tensor.shape[1] != target_length:
        img_tensor = F.interpolate(img_tensor.unsqueeze(0), size=target_length,
                                   mode='linear', align_corners=False).squeeze(0)

    return img_tensor

# ============================================================================
# ========================== DATASET =========================================
# ============================================================================

class MedicalDataset(Dataset):
    """
    Unified dataset for medical imaging with multi-format support.

    Supported formats (via MONAI LoadImage):
    - 3D volumes: nii, nii.gz, npy (3D array)
    - 2D images: png, jpg, bmp, npy (2D array)
    - 1D signals: npy (1D or 2D array)

    Data modes:
    - '1d': Time-series signals from npy files
    - '2d': 2D images (png, jpg, or middle slice of 3D)
    - '3d': 3D volumes for MONAI ViT

    Split:
    - Excel must have 'split' column with values: 'train', 'val', 'test'
    """
    def __init__(self, excel_path, tokenizer, data_mode='3d', split='train', require_text=True):
        """
        Args:
            excel_path: Path to Excel file with data
            tokenizer: Text tokenizer (can be None if require_text=False)
            data_mode: '1d', '2d', or '3d'
            split: 'train', 'val', or 'test'
            require_text: If True (default), filter out rows without text (for CLIP).
                         If False, only require image path (for MAE pretraining).
        """
        self.data = pd.read_excel(excel_path, engine='openpyxl')
        self.text_column = cfg.text_column
        # Support both new (signal_path_column) and legacy (image_column) config names
        self.path_column = getattr(cfg, 'signal_path_column', None) or getattr(cfg, 'image_column', 'path')
        self.require_text = require_text

        # EMR column for fusion (optional, only used when require_text=True)
        self.emr_column = getattr(cfg, 'emr_column', None)
        self.use_emr_fusion = getattr(cfg, 'use_emr_fusion', False) and self.emr_column is not None and require_text

        # Check required columns based on require_text setting
        if require_text:
            # CLIP training: require both text and image path
            required_cols = [self.text_column, self.path_column]
            if self.use_emr_fusion:
                required_cols.append(self.emr_column)
            self.data = self.data.dropna(subset=required_cols)
            self.data = self.data[self.data[self.text_column].str.strip() != '']
            if self.use_emr_fusion:
                self.data = self.data[self.data[self.emr_column].str.strip() != '']
        else:
            # MAE pretraining: only require image path
            self.data = self.data.dropna(subset=[self.path_column])

        # Filter by split column
        if 'split' in self.data.columns:
            self.data = self.data[self.data['split'] == split]
        else:
            raise ValueError("Excel file must have 'split' column with values: 'train', 'val', 'test'")

        # Debug mode: use only a fraction of data
        if cfg.debug_mode:
            n_samples = max(1, int(len(self.data) * cfg.debug_data_fraction))
            self.data = self.data.sample(n=n_samples, random_state=cfg.seed)
            print(f"  [DEBUG MODE] Using {n_samples} samples ({cfg.debug_data_fraction*100:.0f}% of data)")

        self.data = self.data.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.data_mode = data_mode
        # Support both new (data_root) and legacy (image_root) config names
        self.data_root = getattr(cfg, 'data_root', None) or getattr(cfg, 'image_root', '') or ''
        self.split = split

        # Signal Augmentation (train only, conservative)
        self.use_augmentation = cfg.use_augmentation and (split == 'train')
        if self.use_augmentation:
            self.augment = Compose([
                RandGaussianNoise(prob=cfg.aug_noise_prob, std=cfg.aug_noise_std),
                RandAdjustContrast(prob=cfg.aug_contrast_prob, gamma=(0.9, 1.1)),
                RandGaussianSmooth(prob=cfg.aug_smooth_prob, sigma_x=(0.5, 1.0),
                                   sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),
            ])
        else:
            self.augment = None

        # Text Augmentation (train only, and only when text is required)
        self.use_text_augmentation = cfg.use_text_augmentation and (split == 'train') and require_text
        if self.use_text_augmentation:
            self.text_augment = TextAugmentation(
                prob=cfg.text_aug_prob,
                aeda_prob=cfg.text_aug_aeda_prob,
                aeda_ratio=cfg.text_aug_aeda_ratio,
                sent_drop_prob=cfg.text_aug_sent_drop_prob,
                sent_shuffle_prob=cfg.text_aug_shuffle_prob,
            )
        else:
            self.text_augment = None

        # Print dataset info
        mode_str = "CLIP (text required)" if require_text else "MAE (images only)"
        print(f"Dataset ({split}, {mode_str}): {len(self.data)} samples, data_mode: {data_mode}")
        if self.use_augmentation:
            print(f"  Signal Augmentation: ON (noise={cfg.aug_noise_prob}, contrast={cfg.aug_contrast_prob}, smooth={cfg.aug_smooth_prob})")
        if self.use_text_augmentation:
            print(f"  Text Augmentation: ON (prob={cfg.text_aug_prob}, aeda={cfg.text_aug_aeda_prob:.0%}, shuffle={cfg.text_aug_shuffle_prob:.0%}, drop={cfg.text_aug_sent_drop_prob:.0%})")
        if self.data_root:
            print(f"  Data root: {self.data_root}")
        if self.use_emr_fusion:
            print(f"  EMR Fusion: ON (column={self.emr_column})")

    def __len__(self):
        return len(self.data)

    def _get_signal_path(self, row):
        """Get full signal/image path, handling relative paths."""
        path = row[self.path_column]
        if self.data_root and not os.path.isabs(path):
            path = os.path.join(self.data_root, path)
        return path

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        signal_path = self._get_signal_path(row)

        # Text processing only when required (CLIP training)
        text = None
        if self.require_text:
            text = preprocess_text(row[self.text_column])
            # Apply text augmentation (train only)
            if self.text_augment is not None:
                text = self.text_augment(text)

        if self.data_mode == '3d':
            # 3D ViT expects (1, D, H, W) - single channel 3D volume
            # Supports: nii, nii.gz, npy (3D)
            img_np = load_image_universal(signal_path)
            img_np = preprocess_3d_volume(img_np)
            img_tensor = torch.from_numpy(img_np).float().unsqueeze(0)  # (1, D, H, W)
            # Apply augmentation (train only)
            if self.augment is not None:
                img_tensor = self.augment(img_tensor)

        elif self.data_mode == '2d':
            # 2D images: png, jpg, bmp, or middle slice of 3D volume
            img_np = load_image_universal(signal_path)

            if img_np.ndim == 3 and img_np.shape[2] > 4:
                # It's a 3D volume, take middle slice
                img_np = np.transpose(img_np, (2, 0, 1))  # (H, W, D) -> (D, H, W)
                middle_idx = img_np.shape[0] // 2
                img_np = img_np[middle_idx]  # (H, W)

            img_tensor = preprocess_2d_image(img_np)  # Uses cfg.input_size internally
            # Apply augmentation (train only)
            if self.augment is not None:
                img_tensor = self.augment(img_tensor.unsqueeze(0)).squeeze(0)

        elif self.data_mode == '1d':
            # 1D time-series signals from npy files
            img_np = load_image_universal(signal_path)
            img_tensor = preprocess_1d_signal(img_np, cfg.signal_length)
            # Apply 1D augmentation (noise only for 1D signals)
            if self.augment is not None and cfg.aug_noise_prob > 0:
                if np.random.random() < cfg.aug_noise_prob:
                    noise = torch.randn_like(img_tensor) * cfg.aug_noise_std
                    img_tensor = img_tensor + noise

        else:
            raise ValueError(f"Unknown data_mode: {self.data_mode}")

        # Tokenize text - only when required (CLIP training)
        text_tokens = None
        emr_tokens = None

        if self.require_text and text is not None:
            tokenized = self.tokenizer(text)
            if hasattr(tokenized, 'items'):
                # BioMedBERT: returns dict with input_ids, attention_mask (as tensors)
                # Squeeze batch dimension since we're processing single text
                text_tokens = {k: v.squeeze(0) for k, v in tokenized.items()}
            else:
                # OpenCLIP: returns tensor directly
                text_tokens = tokenized[0]

            # EMR tokenization (if enabled, only when text is required)
            if self.use_emr_fusion:
                emr_text = preprocess_text(row[self.emr_column])
                # Apply text augmentation to EMR as well (train only)
                if self.text_augment is not None:
                    emr_text = self.text_augment(emr_text)
                emr_tokenized = self.tokenizer(emr_text)
                if hasattr(emr_tokenized, 'items'):
                    emr_tokens = {k: v.squeeze(0) for k, v in emr_tokenized.items()}
                else:
                    emr_tokens = emr_tokenized[0]

        return img_tensor, text_tokens, emr_tokens

    def get_raw_texts(self, n_samples=None):
        """Get raw text strings for visualization (e.g., t-SNE labeling)."""
        if n_samples is None:
            n_samples = len(self.data)
        n_samples = min(n_samples, len(self.data))
        return [preprocess_text(self.data.iloc[i][self.text_column]) for i in range(n_samples)]

    def get_class_labels(self, n_samples=None):
        """Get class labels for visualization (e.g., t-SNE coloring).

        Returns:
            list of class labels if class_column exists, None otherwise
        """
        class_col = getattr(cfg, 'class_column', None)
        if class_col is None or class_col not in self.data.columns:
            return None
        if n_samples is None:
            n_samples = len(self.data)
        n_samples = min(n_samples, len(self.data))
        return [self.data.iloc[i][class_col] for i in range(n_samples)]


def collate_fn(batch):
    """
    Custom collate function to handle both OpenCLIP and BioMedBERT tokenized outputs.
    - OpenCLIP: text_tokens is a tensor
    - BioMedBERT: text_tokens is a dict with 'input_ids', 'attention_mask', etc.
    Also handles optional EMR tokens for fusion.
    """
    images, texts, emrs = zip(*batch)

    # Stack images
    images = torch.stack(images, dim=0)

    # Handle text tokens
    if isinstance(texts[0], dict):
        # BioMedBERT: stack each key separately
        text_batch = {}
        for key in texts[0].keys():
            text_batch[key] = torch.stack([t[key] for t in texts], dim=0)
    else:
        # OpenCLIP: simple stack
        text_batch = torch.stack(texts, dim=0)

    # Handle EMR tokens (optional)
    emr_batch = None
    if emrs[0] is not None:
        if isinstance(emrs[0], dict):
            emr_batch = {}
            for key in emrs[0].keys():
                emr_batch[key] = torch.stack([e[key] for e in emrs], dim=0)
        else:
            emr_batch = torch.stack(emrs, dim=0)

    return images, text_batch, emr_batch


# ============================================================================
# ========================== 3DINO ViT MODEL =================================
# ============================================================================

# ============================================================================
# ========================== FUSION MODULES ==================================
# ============================================================================

class GatedFusion(nn.Module):
    """
    Gated Fusion module for combining Signal and EMR features.

    Uses a learnable gate to adaptively weight the contribution of each modality.
    gate = sigmoid(W * [signal; emr])
    fused = gate * signal + (1 - gate) * emr
    output = proj([fused; signal])  # Residual connection with signal
    """
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.proj = nn.Linear(dim * 2, dim)

    def forward(self, signal_feat, emr_feat):
        """
        Args:
            signal_feat: (B, dim) - Signal encoder features
            emr_feat: (B, dim) - EMR text encoder features
        Returns:
            fused: (B, dim) - Fused features
        """
        concat = torch.cat([signal_feat, emr_feat], dim=-1)
        gate = self.gate(concat)  # [0, 1] range weights
        fused = gate * signal_feat + (1 - gate) * emr_feat
        # Residual connection with signal for stability
        output = self.proj(torch.cat([fused, signal_feat], dim=-1))
        return output


class CrossAttentionFusion(nn.Module):
    """
    Cross-Attention Fusion module for combining Signal and EMR features.

    Signal features attend to EMR features, allowing the model to selectively
    incorporate relevant clinical information from EMR into the signal representation.

    Q = Signal, K = EMR, V = EMR
    """
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, signal_feat, emr_feat):
        """
        Args:
            signal_feat: (B, dim) - Signal encoder features (Query)
            emr_feat: (B, dim) - EMR text encoder features (Key, Value)
        Returns:
            fused: (B, dim) - Fused features
        """
        B, D = signal_feat.shape

        # Project to Q, K, V
        q = self.q_proj(signal_feat).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, 1, D/H)
        k = self.k_proj(emr_feat).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)     # (B, H, 1, D/H)
        v = self.v_proj(emr_feat).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)     # (B, H, 1, D/H)

        # Attention: Q @ K^T / sqrt(d) -> softmax -> @ V
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, 1, 1)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(B, D)  # (B, dim)

        # Output projection with residual connection
        out = self.out_proj(out)
        fused = self.norm(signal_feat + out)

        return fused


class FiLMFusion(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation) Fusion module.

    EMR features generate scale (gamma) and shift (beta) parameters
    to modulate Signal features: output = gamma * signal + beta

    Reference: "FiLM: Visual Reasoning with a General Conditioning Layer" (Perez et al., 2018)
    """
    def __init__(self, dim):
        super().__init__()
        # EMR -> gamma (scale) and beta (shift)
        self.film_generator = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim * 2)  # Output: [gamma, beta]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, signal_feat, emr_feat):
        """
        Args:
            signal_feat: (B, dim) - Signal encoder features
            emr_feat: (B, dim) - EMR text encoder features
        Returns:
            fused: (B, dim) - Modulated features
        """
        # Generate gamma and beta from EMR
        film_params = self.film_generator(emr_feat)  # (B, dim * 2)
        gamma, beta = film_params.chunk(2, dim=-1)   # Each: (B, dim)

        # Apply FiLM: gamma * signal + beta
        modulated = gamma * signal_feat + beta

        # Residual connection with normalization
        fused = self.norm(signal_feat + modulated)

        return fused


def build_fusion_module(fusion_type: str, dim: int, num_heads: int = 8):
    """
    Factory function to create fusion modules.

    Args:
        fusion_type: 'gated', 'cross_attention', or 'film'
        dim: Feature dimension
        num_heads: Number of attention heads (for cross_attention)

    Returns:
        Fusion module
    """
    if fusion_type == 'gated':
        return GatedFusion(dim)
    elif fusion_type == 'cross_attention':
        return CrossAttentionFusion(dim, num_heads=num_heads)
    elif fusion_type == 'film':
        return FiLMFusion(dim)
    else:
        raise ValueError(f"Unknown fusion_type: {fusion_type}. Choose from: 'gated', 'cross_attention', 'film'")


# ============================================================================
# ========================== CLIP MODEL ======================================
# ============================================================================

class CLIPModel(nn.Module):
    """
    Unified CLIP model with multi-dimensional support.

    Data modes:
    - '1d': 1D time-series signals using MONAI ViT (spatial_dims=1)
    - '2d': 2D images using OpenCLIP visual encoder
    - '3d': 3D volumes using MONAI ViT (supports MAE pretrained weights)

    Text encoders:
    - 'openclip': OpenCLIP text encoder
    - 'biomedbert', 'pubmedbert', 'medcpt', 'bge-m3': HuggingFace-based
    """
    def __init__(self):
        super().__init__()

        # Initialize text encoder based on config
        self._init_text_encoder()

        # Initialize signal encoder based on data_mode and encoder_type
        if cfg.data_mode == '1d':
            self._init_1d_encoder()
        elif cfg.data_mode == '2d':
            self._init_2d_encoder()
        elif cfg.data_mode == '3d':
            self._init_3d_encoder()
        else:
            raise ValueError(f"Unknown data_mode: {cfg.data_mode}. Supported: 1d, 2d, 3d")

        # EMR Fusion module (Signal + EMR → Fused)
        self.use_emr_fusion = getattr(cfg, 'use_emr_fusion', False)
        if self.use_emr_fusion:
            fusion_type = getattr(cfg, 'fusion_type', 'gated')
            self.emr_fusion = build_fusion_module(fusion_type, cfg.embed_dim)
            print(f"[EMR Fusion] Enabled - {fusion_type}(dim={cfg.embed_dim})")

        # Learnable temperature (frozen for stable training)
        logit_scale_init = np.log(1 / 0.07)
        self.logit_scale = nn.Parameter(torch.ones([]) * logit_scale_init, requires_grad=False)
        print(f"Initialized logit_scale: {self.logit_scale.exp().item():.2f} (frozen)")

        # SigLIP: learnable bias (only used when loss_type='siglip')
        if cfg.loss_type == 'siglip':
            self.logit_bias = nn.Parameter(torch.ones([]) * cfg.siglip_bias)
            print(f"Initialized logit_bias: {self.logit_bias.item():.2f} (learnable, for SigLIP)")
        else:
            self.logit_bias = None

    def _init_text_encoder(self):
        """Initialize text encoder based on text_encoder_type config.

        Supported types:
        - 'openclip': OpenCLIP text encoder (default CLIP)
        - 'biomedbert': BiomedBERT (PubMed + PMC full-text)
        - 'pubmedbert': PubMedBERT (PubMed abstracts only)
        - 'medcpt': MedCPT-Article-Encoder (contrastive pre-trained)
        - 'bge-m3': BGE-M3 (multilingual, 8192 tokens, heavier model)
        """
        encoder_type = cfg.text_encoder_type.lower()

        if encoder_type == 'openclip':
            self._init_openclip_text()
        elif encoder_type in ['biomedbert', 'pubmedbert', 'medcpt', 'bge-m3']:
            self._init_hf_text_encoder(encoder_type)
        else:
            raise ValueError(f"Unknown text_encoder_type: {cfg.text_encoder_type}. "
                           f"Choose from: 'openclip', 'biomedbert', 'pubmedbert', 'medcpt', 'bge-m3'")

    def _init_openclip_text(self):
        """Initialize OpenCLIP text encoder"""
        print(f"Loading OpenCLIP: {cfg.clip_model_name}, pretrained: {cfg.clip_pretrained}")
        self.clip_model, _, _ = open_clip.create_model_and_transforms(
            cfg.clip_model_name,
            pretrained=cfg.clip_pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(cfg.clip_model_name)

        # Remove CLIP's logit_scale (we use our own)
        if hasattr(self.clip_model, 'logit_scale'):
            delattr(self.clip_model, 'logit_scale')

        # Apply freeze settings
        self._apply_freeze_settings_openclip()

        # For 1d/3d modes, we only need text encoder from CLIP
        if cfg.data_mode in ['1d', '3d']:
            # Freeze CLIP visual (not used)
            for param in self.clip_model.visual.parameters():
                param.requires_grad = False

    def _init_hf_text_encoder(self, encoder_type):
        """Initialize HuggingFace-based text encoder (BiomedBERT, PubMedBERT, MedCPT, BGE-M3)

        Args:
            encoder_type: One of 'biomedbert', 'pubmedbert', 'medcpt', 'bge-m3'
        """
        from transformers import AutoModel, AutoTokenizer

        # Get config for this encoder type
        encoder_config = cfg.text_encoder_configs.get(encoder_type, {})

        # Fallback to legacy config for backward compatibility
        if not encoder_config:
            model_name = cfg.biomedbert_model_name
            embed_dim = cfg.biomedbert_embed_dim
            max_length = cfg.biomedbert_max_length
            pooling = 'cls'
        else:
            model_name = encoder_config['model_name']
            embed_dim = encoder_config['embed_dim']
            max_length = encoder_config['max_length']
            pooling = encoder_config.get('pooling', 'cls')

        # Store config for later use
        self.text_encoder_type = encoder_type
        self.text_encoder_embed_dim = embed_dim
        self.text_encoder_max_length = max_length
        self.text_encoder_pooling = pooling

        print(f"Loading text encoder [{encoder_type.upper()}]: {model_name}")
        print(f"  - Embed dim: {embed_dim}, Max length: {max_length}, Pooling: {pooling}")

        # Load model and tokenizer
        self.bert_model = AutoModel.from_pretrained(model_name)
        self.bert_tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Projection: encoder dim -> common embedding dim
        self.text_projection = nn.Sequential(
            nn.Linear(embed_dim, cfg.text_encoder_output_dim),
            nn.LayerNorm(cfg.text_encoder_output_dim)
        )
        print(f"  - Text projection: {embed_dim}d -> {cfg.text_encoder_output_dim}d")

        # Warn about BGE-M3 model size
        if encoder_type == 'bge-m3':
            print(f"  ⚠ BGE-M3 is a larger model (~355M params). Consider freezing for memory efficiency.")

        # No need for OpenCLIP visual encoder - all modes use MONAI ViT
        self.clip_model = None

        # Custom tokenizer wrapper for compatibility
        self.tokenizer = self._hf_tokenize

        # Freeze text encoder if specified
        if cfg.freeze_text_encoder:
            for param in self.bert_model.parameters():
                param.requires_grad = False
            print(f"  - Text encoder ({encoder_type.upper()}): FROZEN")
        else:
            print(f"  - Text encoder ({encoder_type.upper()}): UNFROZEN (LR={cfg.lr_text_encoder})")

    def _hf_tokenize(self, texts):
        """Tokenize texts for HuggingFace models - returns plain dict with tensors"""
        if isinstance(texts, str):
            texts = [texts]
        encoded = self.bert_tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.text_encoder_max_length,
            return_tensors='pt'
        )
        # Convert BatchEncoding to plain dict for DataLoader compatibility
        return {k: v for k, v in encoded.items()}

    def _apply_freeze_settings_openclip(self):
        """Apply freeze settings for OpenCLIP"""
        # Text encoder freeze
        if cfg.freeze_text_encoder:
            text_params = ['token_embedding', 'positional_embedding', 'transformer',
                          'ln_final', 'text_projection', 'attn_mask']
            for name, param in self.clip_model.named_parameters():
                is_text_param = any(tp in name for tp in text_params)
                if is_text_param:
                    param.requires_grad = False
            print("Text encoder (OpenCLIP): FROZEN")
        else:
            print(f"Text encoder (OpenCLIP): UNFROZEN (LR={cfg.lr_text_encoder})")

        # Note: 2d mode now uses MONAI ViT, freeze handled in _init_2d_encoder

    def _init_3d_encoder(self):
        """Initialize signal encoder for 3D volumes (ViT, CustomViT, or Hiera)"""
        encoder_type = getattr(cfg, 'encoder_type', 'vit')
        patch_size = cfg.get_patch_size(3)  # (D, H, W) patch sizes
        print(f"Initializing {encoder_type.upper()} encoder for 3D volumes...")
        print(f"  Patch size: {patch_size}")

        if encoder_type == 'vit':
            # MONAI ViT for 3D volumes
            self.signal_encoder = MonaiViT(
                in_channels=cfg.input_channels,
                img_size=(cfg.target_depth, cfg.target_height, cfg.target_width),
                patch_size=patch_size,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                spatial_dims=3,
                classification=True,
                num_classes=cfg.embed_dim,
            )
        elif encoder_type == 'custom_vit':
            # Custom ViT with RoPE support
            use_rope = getattr(cfg, 'use_rope', False)
            self.signal_encoder = CustomViT(
                in_channels=cfg.input_channels,
                img_size=(cfg.target_depth, cfg.target_height, cfg.target_width),
                patch_size=patch_size,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                spatial_dims=3,
                num_classes=cfg.embed_dim,
                use_rope=use_rope,
            )
            print(f"  RoPE: {'ENABLED' if use_rope else 'DISABLED'}")
        elif encoder_type == 'hiera':
            self.signal_encoder = HieraEncoder(
                in_channels=cfg.input_channels,
                img_size=(cfg.target_depth, cfg.target_height, cfg.target_width),
                patch_size=patch_size,
                embed_dim=getattr(cfg, 'hiera_embed_dim', 96),
                depths=getattr(cfg, 'hiera_depths', (2, 2, 6, 2)),
                num_heads=getattr(cfg, 'hiera_num_heads', (3, 6, 12, 24)),
                window_size=getattr(cfg, 'hiera_window_size', 8),
                num_classes=cfg.embed_dim,
                spatial_dims=3,
            )
            # Enable multi-layer feature fusion if configured
            if getattr(cfg, 'hiera_multi_layer', True):
                self.signal_encoder.use_multi_layer = True
                print(f"  Multi-layer feature fusion: ENABLED")
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}. Supported: 'vit', 'custom_vit', 'hiera'")

        # Load MAE pretrained weights if enabled
        self._load_mae_pretrained_weights()

        # Freeze encoder if specified
        if cfg.freeze_signal_encoder:
            for param in self.signal_encoder.parameters():
                param.requires_grad = False
            print(f"Signal encoder ({encoder_type.upper()} 3D): FROZEN")
        else:
            print(f"Signal encoder ({encoder_type.upper()} 3D): UNFROZEN (LR={cfg.lr_signal_encoder})")

        # LayerNorm for projection output
        self.encoder_projection = nn.LayerNorm(cfg.embed_dim)
        print(f"{encoder_type.upper()} 3D output: {cfg.embed_dim}d")

    def _init_1d_encoder(self):
        """Initialize signal encoder for 1D time-series (ViT, CustomViT, or Hiera)"""
        encoder_type = getattr(cfg, 'encoder_type', 'vit')
        patch_size = cfg.get_patch_size(1)  # (L,) patch size
        print(f"Initializing {encoder_type.upper()} encoder for 1D signals...")
        print(f"  Patch size: {patch_size}")

        if encoder_type == 'vit':
            # MONAI ViT
            self.signal_encoder = MonaiViT(
                in_channels=cfg.input_channels,
                img_size=(cfg.signal_length,),
                patch_size=patch_size,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                spatial_dims=1,
                classification=True,
                num_classes=cfg.embed_dim,
            )
        elif encoder_type == 'custom_vit':
            # Custom ViT with RoPE support
            use_rope = getattr(cfg, 'use_rope', False)
            self.signal_encoder = CustomViT(
                in_channels=cfg.input_channels,
                img_size=(cfg.signal_length,),
                patch_size=patch_size,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                spatial_dims=1,
                num_classes=cfg.embed_dim,
                use_rope=use_rope,
            )
            print(f"  RoPE: {'ENABLED' if use_rope else 'DISABLED'}")
        elif encoder_type == 'hiera':
            self.signal_encoder = HieraEncoder(
                in_channels=cfg.input_channels,
                img_size=(cfg.signal_length,),
                patch_size=patch_size,
                embed_dim=getattr(cfg, 'hiera_embed_dim', 96),
                depths=getattr(cfg, 'hiera_depths', (2, 2, 6, 2)),
                num_heads=getattr(cfg, 'hiera_num_heads', (3, 6, 12, 24)),
                window_size=getattr(cfg, 'hiera_window_size', 8),
                num_classes=cfg.embed_dim,
                spatial_dims=1,
            )
            # Enable multi-layer feature fusion if configured
            if getattr(cfg, 'hiera_multi_layer', True):
                self.signal_encoder.use_multi_layer = True
                print(f"  Multi-layer feature fusion: ENABLED")
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}. Supported: 'vit', 'custom_vit', 'hiera'")

        # Load MAE pretrained weights if enabled
        self._load_mae_pretrained_weights()

        # Freeze signal encoder if specified
        if cfg.freeze_signal_encoder:
            for param in self.signal_encoder.parameters():
                param.requires_grad = False
            print(f"Signal encoder ({encoder_type.upper()} 1D): FROZEN")
        else:
            print(f"Signal encoder ({encoder_type.upper()} 1D): UNFROZEN (LR={cfg.lr_signal_encoder})")

        # LayerNorm for projection output
        self.encoder_projection = nn.LayerNorm(cfg.embed_dim)
        print(f"{encoder_type.upper()} 1D output: {cfg.embed_dim}d")

    def _load_mae_pretrained_weights(self):
        """Load MAE pretrained weights for signal encoder if enabled.
        Uses shared function from models.py for consistency with train_mae.py.
        """
        load_mae_pretrained_weights(self.signal_encoder, cfg, verbose=True)

    def _init_2d_encoder(self):
        """Initialize signal encoder for 2D images (ViT, CustomViT, or Hiera)"""
        encoder_type = getattr(cfg, 'encoder_type', 'vit')
        patch_size = cfg.get_patch_size(2)  # (H, W) patch sizes
        print(f"Initializing {encoder_type.upper()} encoder for 2D images...")
        print(f"  Patch size: {patch_size}")

        # Get image size from config
        if len(cfg.input_size) >= 2:
            img_size = (cfg.input_size[0], cfg.input_size[1])
        else:
            img_size = (cfg.input_size[0], cfg.input_size[0])

        if encoder_type == 'vit':
            self.signal_encoder = MonaiViT(
                in_channels=cfg.input_channels,
                img_size=img_size,
                patch_size=patch_size,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                spatial_dims=2,
                classification=True,
                num_classes=cfg.embed_dim,
            )
        elif encoder_type == 'custom_vit':
            # Custom ViT with RoPE support
            use_rope = getattr(cfg, 'use_rope', False)
            self.signal_encoder = CustomViT(
                in_channels=cfg.input_channels,
                img_size=img_size,
                patch_size=patch_size,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                spatial_dims=2,
                num_classes=cfg.embed_dim,
                use_rope=use_rope,
            )
            print(f"  RoPE: {'ENABLED' if use_rope else 'DISABLED'}")
        elif encoder_type == 'hiera':
            self.signal_encoder = HieraEncoder(
                in_channels=cfg.input_channels,
                img_size=img_size,
                patch_size=patch_size,
                embed_dim=getattr(cfg, 'hiera_embed_dim', 96),
                depths=getattr(cfg, 'hiera_depths', (2, 2, 6, 2)),
                num_heads=getattr(cfg, 'hiera_num_heads', (3, 6, 12, 24)),
                window_size=getattr(cfg, 'hiera_window_size', 8),
                num_classes=cfg.embed_dim,
                spatial_dims=2,
            )
            # Enable multi-layer feature fusion if configured
            if getattr(cfg, 'hiera_multi_layer', True):
                self.signal_encoder.use_multi_layer = True
                print(f"  Multi-layer feature fusion: ENABLED")
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}. Supported: 'vit', 'custom_vit', 'hiera'")

        # Load MAE pretrained weights if enabled
        self._load_mae_pretrained_weights()

        # Freeze if specified
        if cfg.freeze_signal_encoder:
            for param in self.signal_encoder.parameters():
                param.requires_grad = False
            print(f"Signal encoder ({encoder_type.upper()} 2D): FROZEN")
        else:
            print(f"Signal encoder ({encoder_type.upper()} 2D): UNFROZEN (LR={cfg.lr_signal_encoder})")

        self.encoder_projection = nn.LayerNorm(cfg.embed_dim)
        print(f"{encoder_type.upper()} 2D output: {cfg.embed_dim}d")

    def encode_signal(self, x):
        """
        Encode N-dimensional signals based on data_mode.
        Supports both ViT (MONAI) and Hiera encoders.

        Args:
            x: (B, C, L) for 1d (time-series signal)
               (B, C, H, W) for 2d (2D images)
               (B, C, D, H, W) for 3d (volumetric data)
        Returns:
            features: (B, embed_dim) L2-normalized signal embeddings
        """
        # Both ViT and Hiera return (features, hidden_states)
        features, _ = self.signal_encoder(x)  # (B, embed_dim), hidden_states
        features = self.encoder_projection(features)  # LayerNorm

        return F.normalize(features, dim=-1)

    def encode_text(self, text):
        """Encode text using configured text encoder.

        Supports:
        - OpenCLIP text encoder
        - HuggingFace models (BiomedBERT, PubMedBERT, MedCPT, BGE-M3)
        """
        encoder_type = cfg.text_encoder_type.lower()

        if encoder_type == 'openclip':
            # OpenCLIP encoding
            features = self.clip_model.encode_text(text)
        elif encoder_type in ['biomedbert', 'pubmedbert', 'medcpt', 'bge-m3']:
            # HuggingFace model encoding
            # text is dict with input_ids, attention_mask from tokenizer
            input_ids = text['input_ids']
            attention_mask = text['attention_mask']

            # Move to same device as model
            device = next(self.bert_model.parameters()).device
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            outputs = self.bert_model(input_ids=input_ids, attention_mask=attention_mask)

            # Apply pooling strategy
            pooling = getattr(self, 'text_encoder_pooling', 'cls')
            if pooling == 'cls':
                # Use [CLS] token representation
                features = outputs.last_hidden_state[:, 0, :]  # (B, embed_dim)
            elif pooling == 'mean':
                # Mean pooling over non-padding tokens
                last_hidden = outputs.last_hidden_state  # (B, seq_len, embed_dim)
                mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                sum_embeddings = torch.sum(last_hidden * mask, dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                features = sum_embeddings / sum_mask  # (B, embed_dim)
            else:
                raise ValueError(f"Unknown pooling strategy: {pooling}")

            features = self.text_projection(features)  # (B, embed_dim)
        else:
            raise ValueError(f"Unknown text_encoder_type: {cfg.text_encoder_type}")

        return F.normalize(features, dim=-1)

    def forward(self, image, text, emr_tokens=None):
        """
        Forward pass for CLIP training.

        Args:
            image: Signal/image input
            text: Report text tokens (target for contrastive learning)
            emr_tokens: EMR (초진기록) text tokens for fusion (optional)

        Returns:
            signal_features: Encoded signal features (or fused features if EMR enabled)
            text_features: Encoded report text features
            logit_scale: Temperature parameter
            logit_bias: Bias parameter (for SigLIP)
        """
        signal_features = self.encode_signal(image)
        text_features = self.encode_text(text)

        # EMR Fusion: combine signal with EMR features
        if self.use_emr_fusion and emr_tokens is not None:
            emr_features = self.encode_text(emr_tokens)
            signal_features = self.emr_fusion(signal_features, emr_features)
            # Re-normalize after fusion
            signal_features = F.normalize(signal_features, dim=-1)

        return signal_features, text_features, self.logit_scale, self.logit_bias

    def get_param_groups(self):
        """Get parameter groups with different learning rates"""
        projection_params = []
        text_encoder_params = []
        signal_encoder_params = []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue

            # Projection layers (including EMR fusion)
            if 'encoder_projection' in name or 'depth_transformer' in name or \
               'depth_pos_embed' in name or 'query_token' in name or \
               'emr_fusion' in name or \
               ('text_projection' in name and 'clip_model' not in name):
                projection_params.append(p)
            # Text encoder (BioMedBERT or OpenCLIP)
            elif 'bert_model' in name:
                text_encoder_params.append(p)
            elif 'clip_model' in name and any(tp in name for tp in ['token_embedding', 'positional_embedding',
                                                                      'transformer', 'ln_final', 'text_projection']):
                text_encoder_params.append(p)
            # Signal encoder
            elif 'signal_encoder' in name or 'clip_model.visual' in name:
                signal_encoder_params.append(p)
            else:
                projection_params.append(p)

        param_groups = []
        if projection_params:
            param_groups.append({'params': projection_params, 'lr': cfg.lr_projection, 'name': 'projection'})
        if text_encoder_params:
            param_groups.append({'params': text_encoder_params, 'lr': cfg.lr_text_encoder, 'name': 'text_encoder'})
        if signal_encoder_params:
            param_groups.append({'params': signal_encoder_params, 'lr': cfg.lr_signal_encoder, 'name': 'signal_encoder'})

        return param_groups

# ============================================================================
# ========================== LOSS & METRICS ==================================
# ============================================================================

def gather_features_ddp(features, world_size, rank):
    """Gather features from all processes in distributed training."""
    if world_size <= 1:
        return features
    gathered = [torch.zeros_like(features) for _ in range(world_size)]
    dist.all_gather(gathered, features)
    gathered[rank] = features  # Preserve gradients for local features
    return torch.cat(gathered, dim=0)


class ClipLoss(nn.Module):
    """Contrastive loss with distributed gathering (Softmax-based, original CLIP)"""
    def __init__(self, world_size=1, rank=0):
        super().__init__()
        self.world_size = world_size
        self.rank = rank

    def forward(self, signal_features, text_features, logit_scale, logit_bias=None):
        all_signal_features = gather_features_ddp(signal_features, self.world_size, self.rank)
        all_text_features = gather_features_ddp(text_features, self.world_size, self.rank)

        logit_scale = logit_scale.exp()

        logits_per_signal = logit_scale * signal_features @ all_text_features.t()
        logits_per_text = logit_scale * text_features @ all_signal_features.t()

        batch_size = signal_features.shape[0]
        labels = torch.arange(batch_size, device=signal_features.device) + self.rank * batch_size

        loss_s = F.cross_entropy(logits_per_signal, labels)
        loss_t = F.cross_entropy(logits_per_text, labels)

        return (loss_s + loss_t) / 2


class SigLipLoss(nn.Module):
    """
    SigLIP Loss: Sigmoid Loss for Language-Signal Pre-training.

    Unlike CLIP's softmax cross-entropy, SigLIP uses binary cross-entropy with sigmoid.
    This allows efficient training with smaller batch sizes since it doesn't require
    the full N×N similarity matrix normalization.

    Reference: https://arxiv.org/abs/2303.15343
    """
    def __init__(self, world_size=1, rank=0):
        super().__init__()
        self.world_size = world_size
        self.rank = rank

    def forward(self, signal_features, text_features, logit_scale, logit_bias=None):
        """
        Args:
            signal_features: (B, D) normalized signal embeddings
            text_features: (B, D) normalized text embeddings
            logit_scale: learnable temperature parameter
            logit_bias: learnable bias parameter (important for SigLIP)
        """
        all_signal_features = gather_features_ddp(signal_features, self.world_size, self.rank)
        all_text_features = gather_features_ddp(text_features, self.world_size, self.rank)

        logit_scale = logit_scale.exp()

        # Compute similarity matrix: (local_B, global_B)
        logits = logit_scale * signal_features @ all_text_features.t()

        # Add learnable bias
        if logit_bias is not None:
            logits = logits + logit_bias

        # Create labels: 1 for matching pairs (diagonal), -1 for non-matching
        batch_size = signal_features.shape[0]
        global_batch_size = all_text_features.shape[0]

        # Labels: +1 for positive pairs, -1 for negative pairs
        labels = -torch.ones(batch_size, global_batch_size, device=signal_features.device)
        # Set diagonal (matching pairs) to +1, accounting for rank offset
        start_idx = self.rank * batch_size
        for i in range(batch_size):
            labels[i, start_idx + i] = 1.0

        # SigLIP loss: -log(sigmoid(label * logit))
        # = log(1 + exp(-label * logit))
        loss = F.logsigmoid(labels * logits).sum() / (-batch_size * global_batch_size)

        return loss

@torch.no_grad()
def compute_retrieval_metrics(signal_features, text_features, ks=[1, 5, 10]):
    """
    Compute retrieval metrics: R@k for image-to-text and text-to-image
    """
    # Similarity matrix
    sim = signal_features @ text_features.t()

    metrics = {}
    n = sim.size(0)

    # Image to Text retrieval
    _, i2t_ranks = sim.topk(max(ks), dim=1)
    targets = torch.arange(n, device=sim.device).unsqueeze(1)
    i2t_correct = (i2t_ranks == targets)

    for k in ks:
        metrics[f'i2t_R@{k}'] = i2t_correct[:, :k].any(dim=1).float().mean().item() * 100

    # Text to Image retrieval
    _, t2i_ranks = sim.t().topk(max(ks), dim=1)
    t2i_correct = (t2i_ranks == targets)

    for k in ks:
        metrics[f't2i_R@{k}'] = t2i_correct[:, :k].any(dim=1).float().mean().item() * 100

    return metrics

@torch.no_grad()
def compute_similarity_stats(signal_features, text_features):
    """Compute similarity statistics for monitoring"""
    sim = (signal_features @ text_features.t()).float()

    diagonal = sim.diag()
    n = sim.size(0)

    # Create mask for off-diagonal elements
    mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    off_diagonal = sim[mask]

    return {
        'sim_diagonal_mean': diagonal.mean().item(),
        'sim_diagonal_std': diagonal.std().item(),
        'sim_offdiag_mean': off_diagonal.mean().item(),
        'sim_offdiag_std': off_diagonal.std().item(),
        'sim_gap': (diagonal.mean() - off_diagonal.mean()).item()
    }

@torch.no_grad()
def compute_feature_stats(signal_features, text_features):
    """Compute feature statistics (for collapse detection)"""
    return {
        'signal_feat_std': signal_features.std().item(),
        'txt_feat_std': text_features.std().item(),
        'signal_feat_norm': signal_features.norm(dim=-1).mean().item(),
        'txt_feat_norm': text_features.norm(dim=-1).mean().item()
    }

@torch.no_grad()
def save_tsne_visualization(signal_features, text_features, epoch, output_dir, texts=None, class_labels=None):
    """
    Create CLIP performance visualizations:
    1. Similarity Matrix (Heatmap) - shows image-text alignment quality
    2. Text Embeddings (t-SNE) - with class coloring if available
    3. Image-Text Alignment (t-SNE) - with class coloring if available
    4. Retrieval Metrics - simple R@1, R@5, R@10 bar chart
    """
    # Limit samples for speed
    n_samples = min(cfg.tsne_num_samples, signal_features.size(0))
    signal_feats = signal_features[:n_samples].cpu().numpy()
    txt_feats = text_features[:n_samples].cpu().numpy()

    # Process class labels
    if class_labels is not None:
        class_labels = class_labels[:n_samples]
        unique_classes = sorted(set(class_labels))
        n_classes = len(unique_classes)
        class_to_idx = {c: i for i, c in enumerate(unique_classes)}
        class_indices = np.array([class_to_idx[c] for c in class_labels])
        # Color palette for classes (support up to 10 classes)
        class_colors = plt.cm.tab10(np.linspace(0, 1, max(n_classes, 2)))
    else:
        unique_classes = None
        class_indices = None
        class_colors = None

    # Normalize features for cosine similarity
    signal_feats_norm = signal_feats / (np.linalg.norm(signal_feats, axis=1, keepdims=True) + 1e-8)
    txt_feats_norm = txt_feats / (np.linalg.norm(txt_feats, axis=1, keepdims=True) + 1e-8)

    # Compute similarity matrix
    similarity_matrix = signal_feats_norm @ txt_feats_norm.T  # (N, N)

    # Compute retrieval ranks
    # I2T: for each image, find rank of correct text
    i2t_ranks = []
    for i in range(n_samples):
        sorted_idx = np.argsort(similarity_matrix[i])[::-1]
        rank = np.where(sorted_idx == i)[0][0] + 1
        i2t_ranks.append(rank)
    i2t_ranks = np.array(i2t_ranks)

    # T2I: for each text, find rank of correct image
    t2i_ranks = []
    for i in range(n_samples):
        sorted_idx = np.argsort(similarity_matrix[:, i])[::-1]
        rank = np.where(sorted_idx == i)[0][0] + 1
        t2i_ranks.append(rank)
    t2i_ranks = np.array(t2i_ranks)

    # t-SNE for embedding visualization
    combined_feats = np.vstack([signal_feats, txt_feats])
    tsne = TSNE(n_components=2, perplexity=min(cfg.tsne_perplexity, n_samples - 1),
                random_state=cfg.seed, max_iter=1000)
    embeddings_2d = tsne.fit_transform(combined_feats)
    signal_emb = embeddings_2d[:n_samples]
    txt_emb = embeddings_2d[n_samples:]

    # Compute t-SNE pair distances
    pair_distances = np.linalg.norm(signal_emb - txt_emb, axis=1)

    # Create figure (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # Plot 1: Similarity Matrix Heatmap (no green diagonal)
    ax1 = axes[0, 0]
    n_heatmap = min(50, n_samples)  # Limit for visibility
    sim_subset = similarity_matrix[:n_heatmap, :n_heatmap]
    im = ax1.imshow(sim_subset, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    ax1.set_title(f'Image-Text Similarity Matrix (Epoch {epoch})\nDiagonal = correct pairs')
    ax1.set_xlabel('Text Index')
    ax1.set_ylabel('Image Index')
    plt.colorbar(im, ax=ax1, label='Cosine Similarity')
    # Add statistics
    diag_mean = np.diag(sim_subset).mean()
    off_diag = sim_subset[~np.eye(n_heatmap, dtype=bool)].mean()
    ax1.text(0.02, 0.98, f'Diag mean: {diag_mean:.3f}\nOff-diag mean: {off_diag:.3f}\nGap: {diag_mean - off_diag:.3f}',
             transform=ax1.transAxes, fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Plot 2: Text Embeddings with class coloring (t-SNE)
    ax2 = axes[0, 1]
    if class_indices is not None:
        # Plot each class with different color
        for i, cls in enumerate(unique_classes):
            mask = np.array(class_labels) == cls
            ax2.scatter(txt_emb[mask, 0], txt_emb[mask, 1],
                       c=[class_colors[i]], alpha=0.6, s=20, label=f'Class {cls}')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.set_title(f'Text Embedding t-SNE (by Class)')
    else:
        ax2.scatter(txt_emb[:, 0], txt_emb[:, 1], c='coral', alpha=0.6, s=15)
        ax2.set_title('Text Embedding t-SNE')
    ax2.set_xlabel('t-SNE 1')
    ax2.set_ylabel('t-SNE 2')
    # Add text labels if available (only when no class labels for clarity)
    if texts is not None and class_indices is None:
        for i, txt in enumerate(texts[:n_samples]):
            if txt:
                # Truncate text to 25 chars
                label = txt[:25] + '...' if len(txt) > 25 else txt
                ax2.annotate(label, (txt_emb[i, 0], txt_emb[i, 1]),
                           fontsize=4, alpha=0.7, ha='center', va='bottom')

    # Plot 3: Image-Text Alignment with class coloring
    ax3 = axes[1, 0]
    norm_dist = (pair_distances - pair_distances.min()) / (pair_distances.max() - pair_distances.min() + 1e-8)
    n_show_pairs = min(100, n_samples)
    sorted_idx = np.argsort(pair_distances)[::-1]

    if class_indices is not None:
        # Plot with class colors, use different markers for Image vs Text
        for i, cls in enumerate(unique_classes):
            mask = np.array(class_labels) == cls
            ax3.scatter(signal_emb[mask, 0], signal_emb[mask, 1],
                       c=[class_colors[i]], alpha=0.5, s=25, marker='o', label=f'Image (Class {cls})')
            ax3.scatter(txt_emb[mask, 0], txt_emb[mask, 1],
                       c=[class_colors[i]], alpha=0.5, s=25, marker='^', label=f'Text (Class {cls})')
    else:
        ax3.scatter(signal_emb[:, 0], signal_emb[:, 1], c='blue', alpha=0.4, s=12, label='Image', zorder=2)
        ax3.scatter(txt_emb[:, 0], txt_emb[:, 1], c='red', alpha=0.4, s=12, label='Text', zorder=2)

    # Draw connection lines (only show top pairs by distance for clarity)
    for i in range(n_show_pairs):
        idx = sorted_idx[i]
        if class_indices is not None:
            # Use class color for connection line
            color = class_colors[class_indices[idx]]
            alpha = 0.4
        else:
            color = plt.cm.RdYlGn(1 - norm_dist[idx])
            alpha = 0.6
        ax3.plot([signal_emb[idx, 0], txt_emb[idx, 0]], [signal_emb[idx, 1], txt_emb[idx, 1]],
                 color=color, alpha=alpha, linewidth=0.8, zorder=1)

    if class_indices is not None:
        ax3.set_title(f'Image-Text Alignment by Class (o=Image, ^=Text)')
        # Simplify legend - show only unique class names
        handles, labels = ax3.get_legend_handles_labels()
        # Keep only Image labels (one per class)
        unique_labels = []
        unique_handles = []
        for h, l in zip(handles, labels):
            if 'Image' in l and l not in unique_labels:
                unique_labels.append(l.replace('Image ', ''))
                unique_handles.append(h)
        ax3.legend(unique_handles, unique_labels, loc='upper right', fontsize=8)
    else:
        ax3.set_title(f'Image-Text Alignment (green=close, red=far)')
        ax3.legend()
    ax3.set_xlabel('t-SNE 1')
    ax3.set_ylabel('t-SNE 2')

    # Plot 4: Simple Retrieval Metrics (R@1, R@5, R@10 only)
    ax4 = axes[1, 1]
    i2t_r1 = (i2t_ranks == 1).mean() * 100
    i2t_r5 = (i2t_ranks <= 5).mean() * 100
    i2t_r10 = (i2t_ranks <= 10).mean() * 100
    t2i_r1 = (t2i_ranks == 1).mean() * 100
    t2i_r5 = (t2i_ranks <= 5).mean() * 100
    t2i_r10 = (t2i_ranks <= 10).mean() * 100

    metrics = ['R@1', 'R@5', 'R@10']
    i2t_vals = [i2t_r1, i2t_r5, i2t_r10]
    t2i_vals = [t2i_r1, t2i_r5, t2i_r10]

    x = np.arange(len(metrics))
    width = 0.35
    bars1 = ax4.bar(x - width/2, i2t_vals, width, label='I→T', color='steelblue', alpha=0.8)
    bars2 = ax4.bar(x + width/2, t2i_vals, width, label='T→I', color='coral', alpha=0.8)

    ax4.set_xlabel('Metric')
    ax4.set_ylabel('Accuracy (%)')
    ax4.set_title(f'Retrieval Performance (Epoch {epoch})')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics)
    ax4.legend()
    ax4.set_ylim(0, 100)
    ax4.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax4.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax4.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    # Save figure
    save_path = os.path.join(output_dir, f'clip_visualization_epoch_{epoch:03d}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_clip_losses(log_dir, train_losses, val_losses, val_interval):
    """Plot CLIP training and validation losses (similar to MAE)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(train_losses['loss']) + 1)
    val_epochs = [i * val_interval for i in range(1, len(val_losses) + 1)]

    # Total Loss
    axes[0].plot(epochs, train_losses['loss'], 'b-', label='Train', linewidth=2)
    if val_losses:
        axes[0].plot(val_epochs, val_losses, 'r-o', label='Val', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Similarity Gap (diagonal - off-diagonal)
    axes[1].plot(epochs, train_losses['sim_gap'], 'g-', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Gap')
    axes[1].set_title('Similarity Gap')
    axes[1].grid(True, alpha=0.3)

    # Diagonal Similarity
    axes[2].plot(epochs, train_losses['diag'], 'm-', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Similarity')
    axes[2].set_title('Diagonal Similarity')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'clip_training_curves.png'), dpi=150)
    plt.close()


# ============================================================================
# ========================== TRAINING ========================================
# ============================================================================

def train_epoch(model, loader, optimizer, criterion, device, scaler, rank, logger, epoch):
    """Train one epoch with comprehensive logging"""
    model.train()
    base_model = models_get_model_base(model)

    # Set encoder modes based on freeze settings and data_mode
    if cfg.data_mode in ['1d', '3d'] and cfg.freeze_signal_encoder:
        if hasattr(base_model, 'signal_encoder'):
            base_model.signal_encoder.eval()
    if cfg.freeze_text_encoder:
        # Set text encoder to eval mode
        encoder_type = cfg.text_encoder_type.lower()
        if encoder_type in ['biomedbert', 'pubmedbert', 'medcpt', 'bge-m3']:
            if hasattr(base_model, 'bert_model'):
                base_model.bert_model.eval()
        else:
            if hasattr(base_model, 'clip_model') and hasattr(base_model.clip_model, 'transformer'):
                base_model.clip_model.transformer.eval()
    # All modes now use signal_encoder (MONAI ViT), handled above

    total_loss = 0
    total_sim_gap = 0
    total_diag = 0

    pbar = tqdm(loader, desc=f"[GPU {rank}] Training", disable=(rank != 0))

    for step, batch in enumerate(pbar):
        images, texts, emr_tokens = batch
        images = images.to(device)
        if isinstance(texts, dict):
            texts = {k: v.to(device) for k, v in texts.items()}
        else:
            texts = texts.to(device)

        # Handle EMR tokens (optional)
        if emr_tokens is not None:
            if isinstance(emr_tokens, dict):
                emr_tokens = {k: v.to(device) for k, v in emr_tokens.items()}
            else:
                emr_tokens = emr_tokens.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda', enabled=cfg.use_amp):
            signal_feats, txt_feats, logit_scale, logit_bias = model(images, texts, emr_tokens)
            loss = criterion(signal_feats, txt_feats, logit_scale, logit_bias)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        # Accumulate similarity stats for epoch average
        if cfg.log_similarity_stats:
            with torch.no_grad():
                sim_stats = compute_similarity_stats(signal_feats, txt_feats)
                total_sim_gap += sim_stats['sim_gap']
                total_diag += sim_stats['sim_diagonal_mean']

        if rank == 0:
            mean_loss = total_loss / (step + 1)
            pbar.set_postfix({'mean_loss': f'{mean_loss:.4f}', 'scale': f'{logit_scale.item():.2f}'})

    # Compute epoch averages
    n_steps = len(loader)
    avg_loss = total_loss / n_steps
    avg_sim_gap = total_sim_gap / n_steps if cfg.log_similarity_stats else 0
    avg_diag = total_diag / n_steps if cfg.log_similarity_stats else 0

    return avg_loss, avg_sim_gap, avg_diag

@torch.no_grad()
def validate(model, loader, criterion, device, rank):
    """Validate and return features for metrics"""
    model.eval()
    total_loss = 0
    all_signal_feats = []
    all_txt_feats = []

    pbar = tqdm(loader, desc=f"[GPU {rank}] Validation", disable=(rank != 0))

    for batch in pbar:
        images, texts, emr_tokens = batch
        images = images.to(device)
        # Handle text tokens (dict for BioMedBERT, tensor for OpenCLIP)
        if isinstance(texts, dict):
            texts = {k: v.to(device) for k, v in texts.items()}
        else:
            texts = texts.to(device)

        # Handle EMR tokens (optional)
        if emr_tokens is not None:
            if isinstance(emr_tokens, dict):
                emr_tokens = {k: v.to(device) for k, v in emr_tokens.items()}
            else:
                emr_tokens = emr_tokens.to(device)

        with torch.amp.autocast('cuda', enabled=cfg.use_amp):
            signal_feats, txt_feats, logit_scale, logit_bias = model(images, texts, emr_tokens)
            loss = criterion(signal_feats, txt_feats, logit_scale, logit_bias)

        total_loss += loss.item()
        # Move to CPU to save GPU memory
        all_signal_feats.append(signal_feats.cpu())
        all_txt_feats.append(txt_feats.cpu())

    all_signal_feats = torch.cat(all_signal_feats, dim=0)
    all_txt_feats = torch.cat(all_txt_feats, dim=0)

    return total_loss / len(loader), all_signal_feats, all_txt_feats

def train(rank=0, world_size=1, config_path=None, debug_mode=False):
    """Unified training function for single and multi-GPU"""
    use_ddp = world_size > 1

    # For DDP spawned processes, MUST reload config (spawned processes don't inherit global state)
    if use_ddp:
        if config_path is None:
            raise ValueError("config_path is required for DDP training")
        cfg.load_from_yaml(config_path)
        config_name = os.path.splitext(os.path.basename(config_path))[0]
        cfg.output_dir = f"./logs/{config_name}"
        cfg.debug_mode = debug_mode

    if use_ddp:
        setup_distributed(rank, world_size)

    set_seed(cfg.seed + rank)
    device = torch.device(f'cuda:{rank}')

    # Create output directory
    if rank == 0:
        os.makedirs(cfg.output_dir, exist_ok=True)

    # Logger
    log_path = os.path.join(cfg.output_dir, cfg.log_file)
    metrics_path = os.path.join(cfg.output_dir, cfg.metrics_csv)
    logger = Logger(log_path, metrics_path, rank=rank)

    if rank == 0:
        logger.log(f"\n{'='*80}")
        logger.log(f"Training on {world_size} GPU(s)" + (" with DDP" if use_ddp else ""))
        logger.log(f"{'='*80}")
        logger.log(f"\n[Configuration]")
        logger.log(f"  Data Mode: {cfg.data_mode}")
        logger.log(f"  Batch size: {cfg.batch_size}" + (f" x {world_size} GPUs = {cfg.batch_size * world_size}" if use_ddp else ""))
        logger.log(f"\n[Signal Encoder]")
        dim_name = {'1d': '1D', '2d': '2D', '3d': '3D'}[cfg.data_mode]
        logger.log(f"  Type: MONAI ViT {dim_name} (encoder_type={getattr(cfg, 'encoder_type', 'vit')})")
        logger.log(f"  Embed dim: {cfg.monai_embed_dim}, Patch: {cfg.monai_patch_size}, Heads: {cfg.monai_num_heads}, Layers: {cfg.monai_num_layers}")
        logger.log(f"  MAE Pretrained: {cfg.use_pretrained_signal_encoder}")
        logger.log(f"  Status: {'FROZEN' if cfg.freeze_signal_encoder else 'TRAINABLE'}")
        logger.log(f"\n[Text Encoder]")
        logger.log(f"  Type: {cfg.text_encoder_type}")
        logger.log(f"  Status: {'FROZEN' if cfg.freeze_text_encoder else 'TRAINABLE'}")
        logger.log(f"\n[Learning Rates]")
        logger.log(f"  Projection: {cfg.lr_projection}")
        logger.log(f"  Text encoder: {cfg.lr_text_encoder}")
        logger.log(f"  Signal encoder: {cfg.lr_signal_encoder}")
        logger.log(f"{'='*80}\n")

    # Model initialization with DDP-safe HuggingFace loading
    # Rank 0 initializes first (downloads/caches HuggingFace models)
    import torch.distributed as dist  # Local import for DDP barrier
    if use_ddp:
        if rank == 0:
            model = CLIPModel().to(device)
        dist.barrier()  # Wait for rank 0 to finish caching
        if rank != 0:
            model = CLIPModel().to(device)
        dist.barrier()  # Ensure all ranks have initialized
        # HuggingFace text encoders may have unused parameters
        find_unused = cfg.text_encoder_type.lower() in ['biomedbert', 'pubmedbert', 'medcpt', 'bge-m3']
        model = wrap_model_ddp(model, rank, find_unused_parameters=find_unused)
    else:
        model = CLIPModel().to(device)

    base_model = models_get_model_base(model)
    tokenizer = base_model.tokenizer

    # EDA (rank 0 only)
    if rank == 0:
        temp_data = pd.read_excel(cfg.excel_file, engine='openpyxl')
        run_text_eda(temp_data, cfg.text_column, logger, tokenizer=tokenizer)
        if cfg.data_mode != '1d':
            images_ok = run_image_eda(temp_data, logger, num_samples=cfg.eda_image_samples)
            if not images_ok:
                logger.log("WARNING: Proceeding with training despite missing images.")
        del temp_data

    if use_ddp:
        dist.barrier()

    # Check split column
    temp_df = pd.read_excel(cfg.excel_file, engine='openpyxl', nrows=1)
    if 'split' not in temp_df.columns:
        raise ValueError("Excel file must have 'split' column with values: 'train', 'val', 'test'")
    del temp_df

    if rank == 0:
        logger.log(f"\n[Dataset Split] Using 'split' column (train/val/test)")

    train_ds = MedicalDataset(cfg.excel_file, tokenizer, data_mode=cfg.data_mode, split='train')
    val_ds = MedicalDataset(cfg.excel_file, tokenizer, data_mode=cfg.data_mode, split='val')

    # Curriculum Sampler (Easy-to-Hard, single GPU only)
    curriculum_sampler = None
    if getattr(cfg, 'curriculum_easy_to_hard', False) and not use_ddp:
        curriculum_sampler = CurriculumSampler(train_ds, train_ds.text_column, cfg.seed)
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, sampler=curriculum_sampler,
            num_workers=cfg.num_workers, collate_fn=collate_fn, drop_last=True
        )
        if rank == 0:
            logger.log(f"[Curriculum] Easy-to-Hard enabled (text_length metric)")
    else:
        train_loader = create_dataloader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, collate_fn=collate_fn,
            use_ddp=use_ddp, rank=rank, world_size=world_size, drop_last=True
        )

    val_loader = create_dataloader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
        use_ddp=use_ddp, rank=rank, world_size=world_size
    )
    train_sampler = train_loader.sampler if use_ddp else None

    if rank == 0:
        logger.log(f"Dataset: Train={len(train_ds)}, Val={len(val_ds)}")

    # Optimizer
    param_groups = base_model.get_param_groups()
    if rank == 0:
        logger.log(f"\n[Trainable Parameters]")
        for pg in param_groups:
            n_params = sum(p.numel() for p in pg['params'])
            logger.log(f"  {pg['name']}: {n_params:,} params (LR={pg['lr']})")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

    # Scheduler
    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        else:
            progress = (epoch - cfg.warmup_epochs) / (cfg.epochs - cfg.warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Loss and scaler
    if cfg.loss_type == 'siglip':
        criterion = SigLipLoss(world_size=world_size, rank=rank)
        if rank == 0:
            logger.log(f"Using SigLIP loss (sigmoid-based, efficient for small batches)")
    else:
        criterion = ClipLoss(world_size=world_size, rank=rank)
        if rank == 0:
            logger.log(f"Using CLIP loss (softmax-based)")
    scaler = torch.amp.GradScaler('cuda') if cfg.use_amp else None

    # SWA (Stochastic Weight Averaging) setup
    swa_model = None
    swa_scheduler = None
    swa_start = None
    if getattr(cfg, 'use_swa', False):
        swa_model = AveragedModel(model)
        swa_start = int(cfg.epochs * getattr(cfg, 'swa_start_ratio', 0.75))
        if rank == 0:
            logger.log(f"[SWA] Enabled - will start averaging at epoch {swa_start + 1}")

    # Initialize training state
    start_epoch = 0
    best_val_loss = float('inf')

    # Training history for curves (like MAE)
    train_losses_history = {'loss': [], 'sim_gap': [], 'diag': []}
    val_losses_history = []

    # Weight loading priority: CLIP checkpoint → MAE checkpoint → scratch
    # Note: Always starts from epoch 0 (no optimizer/scheduler resume)
    clip_checkpoint = f"{cfg.output_dir}/best_model_{cfg.data_mode}.pt"
    mae_checkpoint = f"{cfg.output_dir}/mae_best.pt"

    if os.path.exists(clip_checkpoint):
        # Load CLIP weights only (model weights, use best_val_loss as reference)
        if rank == 0:
            logger.log(f"\n[Init] Found CLIP checkpoint: {clip_checkpoint}")
        try:
            checkpoint = torch.load(clip_checkpoint, map_location=device, weights_only=False)
            if 'model_state_dict' in checkpoint:
                base_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                base_model.load_state_dict(checkpoint)

            # Use previous best_val_loss as reference (but don't resume epoch)
            if 'best_val_loss' in checkpoint:
                best_val_loss = checkpoint['best_val_loss']

            if rank == 0:
                prev_epoch = checkpoint.get('epoch', 0) + 1
                logger.log(f"  Loaded CLIP weights (trained {prev_epoch} epochs, best_val_loss={best_val_loss:.4f})")
                logger.log(f"  Training will start fresh from epoch 1")
        except Exception as e:
            if rank == 0:
                logger.log(f"  Warning: Failed to load CLIP checkpoint: {e}")
                logger.log(f"  Falling back to MAE checkpoint...")
            # Try MAE checkpoint as fallback
            if os.path.exists(mae_checkpoint):
                load_mae_pretrained_weights(base_model.signal_encoder, cfg, verbose=(rank == 0))
            else:
                if rank == 0:
                    logger.log(f"  No MAE checkpoint found. Training from scratch.")

    elif os.path.exists(mae_checkpoint):
        # Load MAE weights (encoder only)
        if rank == 0:
            logger.log(f"\n[Init] No CLIP checkpoint. Loading MAE weights: {mae_checkpoint}")
        load_mae_pretrained_weights(base_model.signal_encoder, cfg, verbose=(rank == 0))

    else:
        # Train from scratch
        if rank == 0:
            logger.log(f"\n[Init] No checkpoint found. Training from scratch.")

    # Full resume mode (restore optimizer/scheduler/epoch) - only if explicitly requested
    if cfg.resume_checkpoint and os.path.exists(cfg.resume_checkpoint):
        if rank == 0:
            logger.log(f"\n[Full Resume] Loading full state from: {cfg.resume_checkpoint}")
        checkpoint = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)

        if 'model_state_dict' in checkpoint:
            base_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            base_model.load_state_dict(checkpoint)

        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
        if 'best_val_loss' in checkpoint:
            best_val_loss = checkpoint['best_val_loss']
        if 'scaler_state_dict' in checkpoint and scaler is not None:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])

        if rank == 0:
            logger.log(f"  Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    # Training loop
    for epoch in range(start_epoch, cfg.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        # Curriculum Learning Updates
        curr_log = []
        if getattr(cfg, 'curriculum_temperature', False):
            s = CurriculumScheduler(cfg.curriculum_temp_start, cfg.curriculum_temp_end, cfg.epochs)
            t = s.get(epoch)
            base_model.logit_scale.data.fill_(np.log(1.0 / t))
            curr_log.append(f"temp={t:.3f}")

        if getattr(cfg, 'curriculum_text_aug', False) and train_ds.text_augment:
            s = CurriculumScheduler(cfg.curriculum_aug_start, cfg.curriculum_aug_end, cfg.epochs)
            train_ds.text_augment.prob = s.get(epoch)
            curr_log.append(f"aug={train_ds.text_augment.prob:.2f}")

        if curriculum_sampler:
            s = CurriculumScheduler(cfg.curriculum_sample_start, cfg.curriculum_sample_end, cfg.epochs)
            curriculum_sampler.set_ratio(s.get(epoch))
            curriculum_sampler.set_epoch(epoch)
            curr_log.append(f"samples={len(curriculum_sampler)}/{len(train_ds)}")

        # Gradual freeze: freeze text_projection after N epochs
        freeze_after = getattr(cfg, 'freeze_text_projection_after', 0)
        if freeze_after > 0 and epoch == freeze_after:
            if hasattr(base_model, 'text_projection'):
                for param in base_model.text_projection.parameters():
                    param.requires_grad = False
                if rank == 0:
                    logger.log(f"\n[Epoch {epoch+1}] Text projection FROZEN for stable text embeddings")

        if rank == 0:
            logger.log(f"\n{'='*80}")
            logger.log(f"Epoch {epoch+1}/{cfg.epochs}")
            if curr_log:
                logger.log(f"[Curriculum] {', '.join(curr_log)}")
            logger.log(f"{'='*80}")

        # Train
        train_loss, train_sim_gap, train_diag = train_epoch(model, train_loader, optimizer, criterion, device, scaler, rank, logger, epoch)
        scheduler.step()

        # SWA update (after swa_start epoch)
        if swa_model is not None and epoch >= swa_start:
            swa_model.update_parameters(model)
            if rank == 0 and epoch == swa_start:
                logger.log(f"[SWA] Started weight averaging at epoch {epoch + 1}")

        # Gather train loss (DDP only)
        if use_ddp:
            train_loss_tensor = torch.tensor(train_loss).to(device)
            dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
            train_loss = train_loss_tensor.item() / world_size

        # Validation (every N epochs)
        do_eval = (epoch + 1) % cfg.eval_every_n_epochs == 0 or (epoch + 1) == cfg.epochs
        val_loss, val_signal_feats, val_txt_feats = None, None, None

        if do_eval:
            val_loss, val_signal_feats, val_txt_feats = validate(model, val_loader, criterion, device, rank)
            if use_ddp:
                val_loss_tensor = torch.tensor(val_loss).to(device)
                dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
                val_loss = val_loss_tensor.item() / world_size

        if rank == 0:
            metrics = {'train_loss': train_loss}
            if cfg.log_similarity_stats:
                metrics['train_sim_gap'] = train_sim_gap
                metrics['train_diag'] = train_diag

            if do_eval:
                metrics['val_loss'] = val_loss

                # Retrieval metrics
                if (epoch + 1) % cfg.compute_retrieval_every_n_epochs == 0:
                    max_samples = min(500, val_signal_feats.size(0))
                    retrieval_metrics = compute_retrieval_metrics(val_signal_feats[:max_samples], val_txt_feats[:max_samples])
                    metrics.update(retrieval_metrics)
                    logger.log(f"  Retrieval: I2T R@1={retrieval_metrics['i2t_R@1']:.1f}%, "
                              f"R@5={retrieval_metrics['i2t_R@5']:.1f}%, T2I R@1={retrieval_metrics['t2i_R@1']:.1f}%")

                if cfg.log_feature_variance:
                    metrics.update(compute_feature_stats(val_signal_feats, val_txt_feats))
                if cfg.log_similarity_stats:
                    val_sim_stats = compute_similarity_stats(val_signal_feats[:500], val_txt_feats[:500])
                    metrics['val_sim_gap'] = val_sim_stats['sim_gap']
                    metrics['val_diag'] = val_sim_stats['sim_diagonal_mean']

                # Visualization
                if cfg.save_tsne_every_n_epochs > 0 and (epoch + 1) % cfg.save_tsne_every_n_epochs == 0:
                    val_texts = val_ds.get_raw_texts(cfg.tsne_num_samples) if hasattr(val_ds, 'get_raw_texts') else None
                    val_class_labels = val_ds.get_class_labels(cfg.tsne_num_samples) if hasattr(val_ds, 'get_class_labels') else None
                    save_tsne_visualization(val_signal_feats, val_txt_feats, epoch + 1, cfg.output_dir,
                                           texts=val_texts, class_labels=val_class_labels)

            logger.log_metrics(epoch + 1, metrics)

            # Record losses for training curves
            train_losses_history['loss'].append(train_loss)
            train_losses_history['sim_gap'].append(train_sim_gap)
            train_losses_history['diag'].append(train_diag)
            if do_eval:
                val_losses_history.append(val_loss)

            # Summary
            logger.log(f"\nEpoch {epoch+1} Summary:")
            logger.log(f"  Train - Loss: {train_loss:.4f}, Sim Gap: {train_sim_gap:.4f}, Diag: {train_diag:.4f}")
            if do_eval:
                logger.log(f"  Val   - Loss: {val_loss:.4f}, Sim Gap: {metrics.get('val_sim_gap', 0):.4f}, Diag: {metrics.get('val_diag', 0):.4f}")

                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_path = f"{cfg.output_dir}/best_model_{cfg.data_mode}.pt"
                    ckpt = {
                        'epoch': epoch,
                        'model_state_dict': base_model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_val_loss': best_val_loss,
                        'config': {'data_mode': cfg.data_mode, 'text_encoder_type': cfg.text_encoder_type, 'embed_dim': cfg.embed_dim}
                    }
                    if scaler is not None:
                        ckpt['scaler_state_dict'] = scaler.state_dict()
                    torch.save(ckpt, save_path)
                    logger.log(f"  *** Best model saved! (Val: {best_val_loss:.4f}) ***")
                else:
                    logger.log(f"  No improvement (Best: {best_val_loss:.4f})")

            # Plot training curves periodically (like MAE)
            if (epoch + 1) % 5 == 0 or epoch == cfg.epochs - 1:
                plot_clip_losses(cfg.output_dir, train_losses_history, val_losses_history, cfg.eval_every_n_epochs)

    # SWA: Update batch normalization and save SWA model
    if swa_model is not None and rank == 0:
        logger.log(f"\n[SWA] Updating batch normalization statistics...")
        # Update BN stats with training data
        swa_model.cpu()
        model.cpu()
        update_bn(train_loader, swa_model)
        swa_model.to(device)
        model.to(device)

        # Save SWA model
        swa_save_path = f"{cfg.output_dir}/swa_model_{cfg.data_mode}.pt"
        swa_ckpt = {
            'model_state_dict': swa_model.module.state_dict(),
            'config': {'data_mode': cfg.data_mode, 'text_encoder_type': cfg.text_encoder_type, 'embed_dim': cfg.embed_dim}
        }
        torch.save(swa_ckpt, swa_save_path)
        logger.log(f"[SWA] Model saved to: {swa_save_path}")

    if rank == 0:
        logger.log(f"\n{'='*80}")
        logger.log(f"Training completed! Best Val Loss: {best_val_loss:.4f}")
        if swa_model is not None:
            logger.log(f"SWA model saved to: {cfg.output_dir}/swa_model_{cfg.data_mode}.pt")
        logger.log(f"Metrics saved to: {metrics_path}")
        logger.log(f"{'='*80}\n")

    if use_ddp:
        cleanup_distributed()


def test(checkpoint_path=None):
    """
    Test mode: evaluate model on test split only.

    Usage: python train_clip.py config.yaml --test
    """
    set_seed(cfg.seed)
    device = torch.device('cuda:0')

    # Create output directory
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Logger
    log_path = os.path.join(cfg.output_dir, 'test_log.txt')
    metrics_path = os.path.join(cfg.output_dir, 'test_metrics.csv')
    logger = Logger(log_path, metrics_path, rank=0)

    logger.log(f"\n{'='*80}")
    logger.log(f"TEST MODE")
    logger.log(f"{'='*80}")
    logger.log(f"Data Mode: {cfg.data_mode}")
    logger.log(f"Text Encoder: {cfg.text_encoder_type}")

    # Determine checkpoint path with source tracking
    checkpoint_source = None
    if checkpoint_path is not None:
        checkpoint_source = "--checkpoint argument"
    elif cfg.resume_checkpoint is not None:
        checkpoint_path = cfg.resume_checkpoint
        checkpoint_source = "YAML resume_checkpoint"
    else:
        checkpoint_path = f"{cfg.output_dir}/best_model_{cfg.data_mode}.pt"
        checkpoint_source = "default path"

    if not os.path.exists(checkpoint_path):
        logger.log(f"\nERROR: Checkpoint not found: {checkpoint_path}")
        logger.log("Please specify checkpoint path in YAML (resume_checkpoint) or use --checkpoint argument.")
        return

    logger.log(f"Checkpoint: {checkpoint_path} (from {checkpoint_source})")

    # Model
    model = CLIPModel().to(device)
    tokenizer = model.tokenizer

    # Load checkpoint
    logger.log(f"\nLoading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'epoch' in checkpoint:
            logger.log(f"  Loaded from epoch {checkpoint['epoch'] + 1}")
        if 'best_val_loss' in checkpoint:
            logger.log(f"  Best val loss was: {checkpoint['best_val_loss']:.4f}")
    else:
        model.load_state_dict(checkpoint)

    logger.log(f"  Checkpoint loaded successfully!")

    # Test dataset
    logger.log(f"\nLoading test dataset...")
    try:
        test_ds = MedicalDataset(cfg.excel_file, tokenizer, data_mode=cfg.data_mode, split='test')
    except ValueError as e:
        logger.log(f"ERROR: {e}")
        logger.log("Make sure your Excel file has 'split' column with 'test' values.")
        return

    if len(test_ds) == 0:
        logger.log("ERROR: No test samples found. Check 'split' column in Excel.")
        return

    logger.log(f"Test samples: {len(test_ds)}")

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    # Loss
    if cfg.loss_type == 'siglip':
        criterion = SigLipLoss(world_size=1, rank=0)
    else:
        criterion = ClipLoss(world_size=1, rank=0)

    # Evaluate
    logger.log(f"\nRunning evaluation...")
    test_loss, test_signal_feats, test_txt_feats = validate(model, test_loader, criterion, device, rank=0)

    # Compute metrics
    logger.log(f"\n{'='*80}")
    logger.log(f"TEST RESULTS")
    logger.log(f"{'='*80}")
    logger.log(f"  Loss: {test_loss:.4f}")
    logger.log(f"  Evaluated samples: {test_signal_feats.size(0)}")

    # Retrieval metrics (use up to 1000 for retrieval computation)
    max_retrieval = min(1000, test_signal_feats.size(0))
    retrieval_metrics = compute_retrieval_metrics(
        test_signal_feats[:max_retrieval],
        test_txt_feats[:max_retrieval]
    )

    logger.log(f"\n  Retrieval Metrics (on {max_retrieval} samples):")
    logger.log(f"    Image-to-Text: R@1={retrieval_metrics['i2t_R@1']:.1f}%, "
               f"R@5={retrieval_metrics['i2t_R@5']:.1f}%, R@10={retrieval_metrics['i2t_R@10']:.1f}%")
    logger.log(f"    Text-to-Image: R@1={retrieval_metrics['t2i_R@1']:.1f}%, "
               f"R@5={retrieval_metrics['t2i_R@5']:.1f}%, R@10={retrieval_metrics['t2i_R@10']:.1f}%")

    # Similarity stats
    sim_stats = compute_similarity_stats(test_signal_feats[:max_retrieval], test_txt_feats[:max_retrieval])
    logger.log(f"\n  Similarity Stats:")
    logger.log(f"    Diagonal mean: {sim_stats['sim_diagonal_mean']:.4f}")
    logger.log(f"    Off-diagonal mean: {sim_stats['sim_offdiag_mean']:.4f}")
    logger.log(f"    Gap: {sim_stats['sim_gap']:.4f}")

    # Feature stats
    feat_stats = compute_feature_stats(test_signal_feats, test_txt_feats)
    logger.log(f"\n  Feature Stats:")
    logger.log(f"    Image feat std: {feat_stats['signal_feat_std']:.4f}")
    logger.log(f"    Text feat std: {feat_stats['txt_feat_std']:.4f}")

    # Save metrics to CSV
    all_metrics = {
        'test_loss': test_loss,
        'num_samples': test_signal_feats.size(0),
        **retrieval_metrics,
        **sim_stats,
        **feat_stats
    }
    logger.log_metrics(0, all_metrics)

    # Visualization
    logger.log(f"\nGenerating visualization...")
    test_texts = test_ds.get_raw_texts(cfg.tsne_num_samples) if hasattr(test_ds, 'get_raw_texts') else None
    test_class_labels = test_ds.get_class_labels(cfg.tsne_num_samples) if hasattr(test_ds, 'get_class_labels') else None
    save_tsne_visualization(test_signal_feats, test_txt_feats, 0, cfg.output_dir,
                           texts=test_texts, class_labels=test_class_labels)

    # Rename visualization file for clarity
    old_viz_path = os.path.join(cfg.output_dir, 'clip_viz_epoch_000.png')
    new_viz_path = os.path.join(cfg.output_dir, 'test_visualization.png')
    if os.path.exists(old_viz_path):
        os.rename(old_viz_path, new_viz_path)
        logger.log(f"  Saved: {new_viz_path}")

    old_stats_path = os.path.join(cfg.output_dir, 'clip_stats_epoch_000.csv')
    new_stats_path = os.path.join(cfg.output_dir, 'test_stats.csv')
    if os.path.exists(old_stats_path):
        os.rename(old_stats_path, new_stats_path)
        logger.log(f"  Saved: {new_stats_path}")

    logger.log(f"\n{'='*80}")
    logger.log(f"Test completed!")
    logger.log(f"Results saved to: {cfg.output_dir}")
    logger.log(f"{'='*80}\n")


# ============================================================================
# ========================== MAIN ============================================
# ============================================================================

if __name__ == "__main__":
    import argparse

    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)

    # Parse arguments
    parser = argparse.ArgumentParser(description='CLIP-style training for N-dimensional medical signals')
    parser.add_argument('config', type=str, help='Path to config YAML file')
    parser.add_argument('--test', action='store_true', help='Run test mode (evaluate on test split)')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint path for test mode')
    parser.add_argument('--debug', action='store_true', help='Debug mode: use 10%% of data for quick testing')
    args = parser.parse_args()

    # Validate config file
    if not args.config.endswith(('.yaml', '.yml')):
        print("Error: Config file must be .yaml or .yml")
        print("Usage: python train_clip.py <config.yaml> [--test] [--checkpoint path]")
        sys.exit(1)

    config_path = args.config
    cfg.load_from_yaml(config_path)

    # Apply debug mode if specified
    if args.debug:
        cfg.debug_mode = True
        print("=" * 60)
        print("  DEBUG MODE ENABLED - Using 10% of data")
        print("=" * 60)

    # Set output directory based on config filename
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    cfg.output_dir = f"./logs/{config_name}"
    print(f"Output directory: {cfg.output_dir}")

    # Validate required paths
    if not cfg.excel_file:
        print("Error: excel_file is required in config")
        sys.exit(1)

    # Test mode or Train mode
    if args.test:
        print("Running in TEST mode...")
        test(checkpoint_path=args.checkpoint)
    else:
        # Launch training
        world_size = torch.cuda.device_count()

        if world_size > 1:
            print(f"Launching DDP training on {world_size} GPUs")
            torch.multiprocessing.spawn(train, args=(world_size, config_path, cfg.debug_mode), nprocs=world_size, join=True)
        else:
            print("Single GPU detected.")
            train(rank=0, world_size=1, config_path=None, debug_mode=cfg.debug_mode)
