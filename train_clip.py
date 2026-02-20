import os
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
import re
import argparse
from collections import Counter

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.optim.swa_utils import AveragedModel, update_bn
import pandas as pd
import numpy as np
import open_clip
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from monai.networks.nets import ViT as MonaiViT

from config import cfg, CurriculumScheduler, CurriculumSampler
from data import (
    MedicalDataset, collate_fn, load_image_universal, TextAugmentation,
    preprocess_text,
)
from utils import (
    setup_distributed, cleanup_distributed, wrap_model_ddp,
    create_dataloader, set_seed, get_device, get_model_base,
    Logger, sync_across_processes, is_main_process, auto_find_batch_size,
)
from models import (
    load_mae_pretrained_weights, HieraEncoder, CustomViT,
)


# ============================================================================
# EDA
# ============================================================================

def run_text_eda(data, text_column, logger, tokenizer=None, context_length=77, sample_size=3000):
    logger.log("\n" + "="*80)
    logger.log("TEXT EDA (Exploratory Data Analysis)")
    logger.log("="*80)

    texts = data[text_column].dropna().astype(str).tolist()
    texts = texts[:sample_size]

    if tokenizer is None:
        tokenizer = open_clip.get_tokenizer(cfg.openclip_model_name)

    token_counts = []
    sample_output = tokenizer([texts[0]])
    is_dict_tokenizer = isinstance(sample_output, dict)

    for t in texts:
        output = tokenizer([t])
        if is_dict_tokenizer:
            tokens = output['input_ids'][0]
        else:
            tokens = output[0]
        non_pad = (tokens != 0).sum().item()
        token_counts.append(non_pad)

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

    logger.log(f"\n[Token Length Distribution] (context_length={context_length})")
    bins = [0, 10, 20, 30, 50, 77, float('inf')]
    bin_labels = ['1-10', '11-20', '21-30', '31-50', '51-77', '77+ (truncated)']
    for i in range(len(bins)-1):
        count = sum(1 for l in token_counts if bins[i] < l <= bins[i+1])
        pct = count / len(texts) * 100
        bar = '#' * int(pct / 2)
        logger.log(f"  {bin_labels[i]:>16}: {count:>5} ({pct:>5.1f}%) {bar}")

    truncated = sum(1 for l in token_counts if l >= context_length)
    if truncated > 0:
        logger.log(f"\n  WARNING: {truncated:,} samples ({truncated/len(texts)*100:.1f}%) "
                   f"will be truncated at {context_length} tokens")

    all_words = []
    for t in texts:
        words = re.findall(r'[가-힣]+|[a-zA-Z]+', t.lower())
        all_words.extend(words)

    word_freq = Counter(all_words)
    vocab_size = len(word_freq)

    logger.log(f"\n[Vocabulary Statistics]")
    logger.log(f"  Total tokens: {len(all_words):,}")
    logger.log(f"  Unique tokens (vocab size): {vocab_size:,}")
    logger.log(f"  Token/Sample ratio: {len(all_words)/len(texts):.1f}")

    logger.log(f"\n[Top 20 Most Frequent Words]")
    for word, count in word_freq.most_common(20):
        pct = count / len(all_words) * 100
        logger.log(f"  {word:>20}: {count:>6} ({pct:>5.2f}%)")

    logger.log(f"\n[Data Quality Check]")
    empty_count = sum(1 for t in texts if len(t.strip()) == 0)
    very_short = sum(1 for l in text_lengths if l < 10)
    very_long = sum(1 for l in text_lengths if l > 1000)
    logger.log(f"  Empty texts: {empty_count}")
    logger.log(f"  Very short (<10 chars): {very_short}")
    logger.log(f"  Very long (>1000 chars): {very_long}")

    logger.log(f"\n[Sample Texts (first 3)]")
    for i, t in enumerate(texts[:3]):
        preview = t[:200] + "..." if len(t) > 200 else t
        logger.log(f"  [{i+1}] {preview}")

    logger.log(f"\n[Text Augmentation Preview (10 samples)]")
    preview_aug = TextAugmentation(prob=1.0)
    for i, t in enumerate(texts[:10]):
        if not t or len(t.strip()) == 0:
            continue
        original = t[:80] + "..." if len(t) > 80 else t
        np.random.seed(i)
        rand = np.random.random()
        if rand < preview_aug.aeda_prob:
            method = "AEDA"
        elif rand < preview_aug.aeda_prob + preview_aug.sent_shuffle_prob:
            method = "Shuffle"
        else:
            method = "Dropout"
        np.random.seed(i)
        augmented = preview_aug(t)
        aug_preview = augmented[:80] + "..." if len(augmented) > 80 else augmented
        logger.log(f"  [{i+1}] Original:  {original}")
        logger.log(f"       Augmented: {aug_preview}")
        logger.log(f"       Method:    {method}")
    logger.log("")


def run_image_eda(data, logger, num_samples=10):
    logger.log("\n" + "="*80)
    logger.log("IMAGE EDA (Exploratory Data Analysis)")
    logger.log("="*80)

    data_root = getattr(cfg, 'data_root', '') or ''
    path_column = getattr(cfg, 'signal_path_column', 'path')
    raw_paths = data[path_column].dropna().tolist()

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

    logger.log(f"\n[Sample Paths (first 3)]")
    for i, p in enumerate(image_paths[:3]):
        exists = "EXISTS" if os.path.exists(p) else "NOT FOUND"
        logger.log(f"  [{i+1}] {p}")
        logger.log(f"       -> {exists}")

    sample_paths = image_paths[:min(100, len(image_paths))]
    exists_count = sum(1 for p in sample_paths if os.path.exists(p))
    exists_pct = exists_count / len(sample_paths) * 100 if sample_paths else 0
    logger.log(f"\n[File Existence Check]")
    logger.log(f"  Sampled: {len(sample_paths)} paths")
    logger.log(f"  Found: {exists_count}/{len(sample_paths)} ({exists_pct:.1f}%)")

    if exists_count == 0:
        logger.log(f"\n{'!'*60}")
        logger.log(f"  CRITICAL WARNING: No image files found!")
        logger.log(f"{'!'*60}")
        logger.log("\n" + "="*80 + "\n")
        return False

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
# Fusion Modules
# ============================================================================

class GatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.proj = nn.Linear(dim * 2, dim)

    def forward(self, signal_feat, emr_feat):
        concat = torch.cat([signal_feat, emr_feat], dim=-1)
        gate = self.gate(concat)
        fused = gate * signal_feat + (1 - gate) * emr_feat
        return self.proj(torch.cat([fused, signal_feat], dim=-1))


class CrossAttentionFusion(nn.Module):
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
        B, D = signal_feat.shape
        q = self.q_proj(signal_feat).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(emr_feat).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(emr_feat).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, D)
        out = self.out_proj(out)
        return self.norm(signal_feat + out)


class FiLMFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.film_generator = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim * 2)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, signal_feat, emr_feat):
        film_params = self.film_generator(emr_feat)
        gamma, beta = film_params.chunk(2, dim=-1)
        modulated = gamma * signal_feat + beta
        return self.norm(signal_feat + modulated)


def build_fusion_module(fusion_type, dim, num_heads=8):
    if fusion_type == 'gated':
        return GatedFusion(dim)
    elif fusion_type == 'cross_attention':
        return CrossAttentionFusion(dim, num_heads=num_heads)
    elif fusion_type == 'film':
        return FiLMFusion(dim)
    raise ValueError(f"Unknown fusion_type: {fusion_type}")


# ============================================================================
# CLIP Model
# ============================================================================

class CLIPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self._init_text_encoder()

        if cfg.data_mode == '1d':
            self._init_signal_encoder(1, (cfg.signal_length,))
        elif cfg.data_mode == '2d':
            img_size = tuple(cfg.input_size[:2]) if len(cfg.input_size) >= 2 else (cfg.input_size[0], cfg.input_size[0])
            self._init_signal_encoder(2, img_size)
        elif cfg.data_mode == '3d':
            self._init_signal_encoder(3, (cfg.target_depth, cfg.target_height, cfg.target_width))
        else:
            raise ValueError(f"Unknown data_mode: {cfg.data_mode}")

        self.use_emr_fusion = getattr(cfg, 'use_emr_fusion', False)
        if self.use_emr_fusion:
            fusion_type = getattr(cfg, 'fusion_type', 'gated')
            self.emr_fusion = build_fusion_module(fusion_type, cfg.embed_dim)
            print(f"[EMR Fusion] Enabled - {fusion_type}(dim={cfg.embed_dim})")

        logit_scale_init = np.log(1 / 0.07)
        self.logit_scale = nn.Parameter(torch.ones([]) * logit_scale_init, requires_grad=False)

        if cfg.loss_type == 'siglip':
            self.logit_bias = nn.Parameter(torch.ones([]) * cfg.siglip_bias)
        else:
            self.logit_bias = None

    def _init_signal_encoder(self, spatial_dims, img_size):
        encoder_type = getattr(cfg, 'encoder_type', 'vit')
        patch_size = cfg.get_patch_size(spatial_dims)
        dim_name = {1: '1D', 2: '2D', 3: '3D'}[spatial_dims]
        print(f"Initializing {encoder_type.upper()} encoder for {dim_name}... patch_size={patch_size}")

        if encoder_type == 'vit':
            self.signal_encoder = MonaiViT(
                in_channels=cfg.model_input_channels, img_size=img_size, patch_size=patch_size,
                hidden_size=cfg.monai_embed_dim, mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers, num_heads=cfg.monai_num_heads,
                spatial_dims=spatial_dims, classification=True, num_classes=cfg.embed_dim,
            )
        elif encoder_type == 'custom_vit':
            use_rope = getattr(cfg, 'use_rope', False)
            self.signal_encoder = CustomViT(
                in_channels=cfg.model_input_channels, img_size=img_size, patch_size=patch_size,
                hidden_size=cfg.monai_embed_dim, mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers, num_heads=cfg.monai_num_heads,
                spatial_dims=spatial_dims, num_classes=cfg.embed_dim, use_rope=use_rope,
            )
            print(f"  RoPE: {'ENABLED' if use_rope else 'DISABLED'}")
        elif encoder_type == 'hiera':
            self.signal_encoder = HieraEncoder(
                in_channels=cfg.model_input_channels, img_size=img_size, patch_size=patch_size,
                embed_dim=getattr(cfg, 'hiera_embed_dim', 96),
                depths=getattr(cfg, 'hiera_depths', (2, 2, 6, 2)),
                num_heads=getattr(cfg, 'hiera_num_heads', (3, 6, 12, 24)),
                window_size=getattr(cfg, 'hiera_window_size', 8),
                num_classes=cfg.embed_dim, spatial_dims=spatial_dims,
            )
            if getattr(cfg, 'hiera_multi_layer', True):
                self.signal_encoder.use_multi_layer = True
                print(f"  Multi-layer feature fusion: ENABLED")
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        load_mae_pretrained_weights(self.signal_encoder, cfg, verbose=True)

        if cfg.freeze_signal_encoder:
            for param in self.signal_encoder.parameters():
                param.requires_grad = False
            print(f"Signal encoder ({encoder_type.upper()} {dim_name}): FROZEN")
        else:
            print(f"Signal encoder ({encoder_type.upper()} {dim_name}): UNFROZEN (LR={cfg.lr_signal_encoder})")

        self.encoder_projection = nn.LayerNorm(cfg.embed_dim)

    def _init_text_encoder(self):
        encoder_type = cfg.text_encoder_type.lower()
        if encoder_type == 'openclip':
            self._init_openclip_text()
        elif encoder_type in ['biomedbert', 'pubmedbert', 'medcpt', 'bge-m3']:
            self._init_hf_text_encoder(encoder_type)
        else:
            raise ValueError(f"Unknown text_encoder_type: {cfg.text_encoder_type}")

    def _init_openclip_text(self):
        print(f"Loading OpenCLIP: {cfg.clip_model_name}, pretrained: {cfg.clip_pretrained}")
        self.clip_model, _, _ = open_clip.create_model_and_transforms(
            cfg.clip_model_name, pretrained=cfg.clip_pretrained)
        self.tokenizer = open_clip.get_tokenizer(cfg.clip_model_name)

        if hasattr(self.clip_model, 'logit_scale'):
            delattr(self.clip_model, 'logit_scale')

        if cfg.freeze_text_encoder:
            text_params = ['token_embedding', 'positional_embedding', 'transformer',
                          'ln_final', 'text_projection', 'attn_mask']
            for name, param in self.clip_model.named_parameters():
                if any(tp in name for tp in text_params):
                    param.requires_grad = False
            print("Text encoder (OpenCLIP): FROZEN")
        else:
            print(f"Text encoder (OpenCLIP): UNFROZEN (LR={cfg.lr_text_encoder})")

        if cfg.data_mode in ['1d', '3d']:
            for param in self.clip_model.visual.parameters():
                param.requires_grad = False

    def _init_hf_text_encoder(self, encoder_type):
        from transformers import AutoModel, AutoTokenizer

        encoder_config = cfg.text_encoder_configs.get(encoder_type, {})
        model_name = encoder_config['model_name']
        embed_dim = encoder_config['embed_dim']
        max_length = encoder_config['max_length']
        pooling = encoder_config.get('pooling', 'cls')

        self.text_encoder_type = encoder_type
        self.text_encoder_embed_dim = embed_dim
        self.text_encoder_max_length = max_length
        self.text_encoder_pooling = pooling

        print(f"Loading text encoder [{encoder_type.upper()}]: {model_name}")
        print(f"  - Embed dim: {embed_dim}, Max length: {max_length}, Pooling: {pooling}")

        self.bert_model = AutoModel.from_pretrained(model_name)
        self.bert_tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.text_projection = nn.Sequential(
            nn.Linear(embed_dim, cfg.text_encoder_output_dim),
            nn.LayerNorm(cfg.text_encoder_output_dim)
        )

        self.clip_model = None
        self.tokenizer = self._hf_tokenize

        if cfg.freeze_text_encoder:
            for param in self.bert_model.parameters():
                param.requires_grad = False
            print(f"  - Text encoder ({encoder_type.upper()}): FROZEN")
        else:
            print(f"  - Text encoder ({encoder_type.upper()}): UNFROZEN (LR={cfg.lr_text_encoder})")

    def _hf_tokenize(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        encoded = self.bert_tokenizer(
            texts, padding='max_length', truncation=True,
            max_length=self.text_encoder_max_length, return_tensors='pt')
        return {k: v for k, v in encoded.items()}

    def encode_signal(self, x):
        features, _ = self.signal_encoder(x)
        features = self.encoder_projection(features)
        return F.normalize(features, dim=-1)

    def encode_text(self, text):
        encoder_type = cfg.text_encoder_type.lower()

        if encoder_type == 'openclip':
            features = self.clip_model.encode_text(text)
        elif encoder_type in ['biomedbert', 'pubmedbert', 'medcpt', 'bge-m3']:
            input_ids = text['input_ids']
            attention_mask = text['attention_mask']
            device = next(self.bert_model.parameters()).device
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            outputs = self.bert_model(input_ids=input_ids, attention_mask=attention_mask)

            pooling = getattr(self, 'text_encoder_pooling', 'cls')
            if pooling == 'cls':
                features = outputs.last_hidden_state[:, 0, :]
            elif pooling == 'mean':
                last_hidden = outputs.last_hidden_state
                mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                sum_embeddings = torch.sum(last_hidden * mask, dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                features = sum_embeddings / sum_mask
            else:
                raise ValueError(f"Unknown pooling strategy: {pooling}")

            features = self.text_projection(features)
        else:
            raise ValueError(f"Unknown text_encoder_type: {cfg.text_encoder_type}")

        return F.normalize(features, dim=-1)

    def forward(self, image, text, emr_tokens=None):
        signal_features = self.encode_signal(image)
        text_features = self.encode_text(text)

        if self.use_emr_fusion and emr_tokens is not None:
            emr_features = self.encode_text(emr_tokens)
            signal_features = self.emr_fusion(signal_features, emr_features)
            signal_features = F.normalize(signal_features, dim=-1)

        # Apply operations inside forward() so DDP can track these parameters properly
        # (returning raw nn.Parameter without computation causes DDP "marked ready twice" error)
        logit_scale = self.logit_scale.exp()
        logit_bias = self.logit_bias * 1.0 if self.logit_bias is not None else None
        return signal_features, text_features, logit_scale, logit_bias

    def _get_text_layers(self):
        """Return list of text encoder layers (bottom-to-top order)."""
        encoder_type = cfg.text_encoder_type.lower()
        if encoder_type == 'openclip':
            return list(self.clip_model.transformer.resblocks)
        elif encoder_type in ['biomedbert', 'pubmedbert', 'medcpt', 'bge-m3']:
            return list(self.bert_model.encoder.layer)
        return []

    def set_text_unfreeze_ratio(self, ratio):
        """Unfreeze top `ratio` fraction of text encoder layers (0→all frozen, 1→all open).
        Returns (n_unfrozen, n_total). Layers are unfrozen top-down."""
        layers = self._get_text_layers()
        n_total = len(layers)
        if n_total == 0:
            return 0, 0
        n_unfreeze = int(n_total * ratio)
        for layer in layers[:n_total - n_unfreeze]:
            for p in layer.parameters():
                p.requires_grad = False
        for layer in layers[n_total - n_unfreeze:]:
            for p in layer.parameters():
                p.requires_grad = True
        return n_unfreeze, n_total

    def get_param_groups(self):
        projection_params = []
        text_encoder_params = []
        signal_encoder_params = []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if 'encoder_projection' in name or 'emr_fusion' in name or \
               ('text_projection' in name and 'clip_model' not in name):
                projection_params.append(p)
            elif 'bert_model' in name:
                text_encoder_params.append(p)
            elif 'clip_model' in name and any(tp in name for tp in ['token_embedding', 'positional_embedding',
                                                                      'transformer', 'ln_final', 'text_projection']):
                text_encoder_params.append(p)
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
# Loss & Metrics
# ============================================================================

def gather_features_ddp(features, world_size, rank):
    if world_size <= 1:
        return features
    gathered = [torch.zeros_like(features) for _ in range(world_size)]
    dist.all_gather(gathered, features)
    gathered[rank] = features
    return torch.cat(gathered, dim=0)


class ClipLoss(nn.Module):
    def __init__(self, world_size=1, rank=0):
        super().__init__()
        self.world_size = world_size
        self.rank = rank

    def forward(self, signal_features, text_features, logit_scale, logit_bias=None):
        all_signal = gather_features_ddp(signal_features, self.world_size, self.rank)
        all_text = gather_features_ddp(text_features, self.world_size, self.rank)
        logits_per_signal = logit_scale * signal_features @ all_text.t()
        logits_per_text = logit_scale * text_features @ all_signal.t()
        batch_size = signal_features.shape[0]
        labels = torch.arange(batch_size, device=signal_features.device) + self.rank * batch_size
        loss_s = F.cross_entropy(logits_per_signal, labels)
        loss_t = F.cross_entropy(logits_per_text, labels)
        return (loss_s + loss_t) / 2


class SigLipLoss(nn.Module):
    def __init__(self, world_size=1, rank=0):
        super().__init__()
        self.world_size = world_size
        self.rank = rank

    def forward(self, signal_features, text_features, logit_scale, logit_bias=None):
        all_signal = gather_features_ddp(signal_features, self.world_size, self.rank)
        all_text = gather_features_ddp(text_features, self.world_size, self.rank)
        logits = logit_scale * signal_features @ all_text.t()
        if logit_bias is not None:
            logits = logits + logit_bias
        batch_size = signal_features.shape[0]
        global_batch_size = all_text.shape[0]
        labels = -torch.ones(batch_size, global_batch_size, device=signal_features.device)
        start_idx = self.rank * batch_size
        for i in range(batch_size):
            labels[i, start_idx + i] = 1.0
        loss = F.logsigmoid(labels * logits).sum() / (-batch_size * global_batch_size)
        return loss


@torch.no_grad()
def compute_retrieval_metrics(signal_features, text_features, ks=[1, 5, 10]):
    sim = signal_features @ text_features.t()
    metrics = {}
    n = sim.size(0)
    _, i2t_ranks = sim.topk(max(ks), dim=1)
    targets = torch.arange(n, device=sim.device).unsqueeze(1)
    i2t_correct = (i2t_ranks == targets)
    for k in ks:
        metrics[f'i2t_R@{k}'] = i2t_correct[:, :k].any(dim=1).float().mean().item() * 100
    _, t2i_ranks = sim.t().topk(max(ks), dim=1)
    t2i_correct = (t2i_ranks == targets)
    for k in ks:
        metrics[f't2i_R@{k}'] = t2i_correct[:, :k].any(dim=1).float().mean().item() * 100
    return metrics


@torch.no_grad()
def compute_similarity_stats(signal_features, text_features):
    sim = (signal_features @ text_features.t()).float()
    diagonal = sim.diag()
    n = sim.size(0)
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
    return {
        'signal_feat_std': signal_features.std().item(),
        'txt_feat_std': text_features.std().item(),
        'signal_feat_norm': signal_features.norm(dim=-1).mean().item(),
        'txt_feat_norm': text_features.norm(dim=-1).mean().item()
    }


# ============================================================================
# Visualization
# ============================================================================

@torch.no_grad()
def save_tsne_visualization(signal_features, text_features, epoch, output_dir, texts=None, class_labels=None, suffix=None):
    n_samples = min(cfg.tsne_num_samples, signal_features.size(0))
    signal_feats = signal_features[:n_samples].cpu().numpy()
    txt_feats = text_features[:n_samples].cpu().numpy()

    if class_labels is not None:
        class_labels = class_labels[:n_samples]
        unique_classes = sorted(set(class_labels))
        n_classes = len(unique_classes)
        class_to_idx = {c: i for i, c in enumerate(unique_classes)}
        class_indices = np.array([class_to_idx[c] for c in class_labels])
        class_colors = plt.cm.tab10(np.linspace(0, 1, max(n_classes, 2)))
    else:
        unique_classes = None
        class_indices = None
        class_colors = None

    signal_feats_norm = signal_feats / (np.linalg.norm(signal_feats, axis=1, keepdims=True) + 1e-8)
    txt_feats_norm = txt_feats / (np.linalg.norm(txt_feats, axis=1, keepdims=True) + 1e-8)
    similarity_matrix = signal_feats_norm @ txt_feats_norm.T

    i2t_ranks = []
    for i in range(n_samples):
        sorted_idx = np.argsort(similarity_matrix[i])[::-1]
        rank = np.where(sorted_idx == i)[0][0] + 1
        i2t_ranks.append(rank)
    i2t_ranks = np.array(i2t_ranks)

    t2i_ranks = []
    for i in range(n_samples):
        sorted_idx = np.argsort(similarity_matrix[:, i])[::-1]
        rank = np.where(sorted_idx == i)[0][0] + 1
        t2i_ranks.append(rank)
    t2i_ranks = np.array(t2i_ranks)

    combined_feats = np.vstack([signal_feats, txt_feats])
    tsne = TSNE(n_components=2, perplexity=min(cfg.tsne_perplexity, n_samples - 1),
                random_state=cfg.seed, max_iter=1000)
    embeddings_2d = tsne.fit_transform(combined_feats)
    signal_emb = embeddings_2d[:n_samples]
    txt_emb = embeddings_2d[n_samples:]
    pair_distances = np.linalg.norm(signal_emb - txt_emb, axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # Similarity Matrix
    ax1 = axes[0, 0]
    n_heatmap = min(50, n_samples)
    sim_subset = similarity_matrix[:n_heatmap, :n_heatmap]
    im = ax1.imshow(sim_subset, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    ax1.set_title(f'Image-Text Similarity Matrix (Epoch {epoch})')
    ax1.set_xlabel('Text Index')
    ax1.set_ylabel('Image Index')
    plt.colorbar(im, ax=ax1, label='Cosine Similarity')
    diag_mean = np.diag(sim_subset).mean()
    off_diag = sim_subset[~np.eye(n_heatmap, dtype=bool)].mean()
    ax1.text(0.02, 0.98, f'Diag: {diag_mean:.3f}\nOff-diag: {off_diag:.3f}\nGap: {diag_mean - off_diag:.3f}',
             transform=ax1.transAxes, fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Text Embeddings t-SNE
    ax2 = axes[0, 1]
    if class_indices is not None:
        for i, cls in enumerate(unique_classes):
            mask = np.array(class_labels) == cls
            ax2.scatter(txt_emb[mask, 0], txt_emb[mask, 1], c=[class_colors[i]], alpha=0.6, s=20, label=f'Class {cls}')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.set_title('Text Embedding t-SNE (by Class)')
    else:
        ax2.scatter(txt_emb[:, 0], txt_emb[:, 1], c='coral', alpha=0.6, s=15)
        ax2.set_title('Text Embedding t-SNE')
    ax2.set_xlabel('t-SNE 1')
    ax2.set_ylabel('t-SNE 2')

    # Image-Text Alignment
    ax3 = axes[1, 0]
    norm_dist = (pair_distances - pair_distances.min()) / (pair_distances.max() - pair_distances.min() + 1e-8)
    n_show_pairs = min(100, n_samples)
    sorted_idx = np.argsort(pair_distances)[::-1]

    if class_indices is not None:
        for i, cls in enumerate(unique_classes):
            mask = np.array(class_labels) == cls
            ax3.scatter(signal_emb[mask, 0], signal_emb[mask, 1], c=[class_colors[i]], alpha=0.5, s=25, marker='o')
            ax3.scatter(txt_emb[mask, 0], txt_emb[mask, 1], c=[class_colors[i]], alpha=0.5, s=25, marker='^')
    else:
        ax3.scatter(signal_emb[:, 0], signal_emb[:, 1], c='blue', alpha=0.4, s=12, label='Image', zorder=2)
        ax3.scatter(txt_emb[:, 0], txt_emb[:, 1], c='red', alpha=0.4, s=12, label='Text', zorder=2)

    for i in range(n_show_pairs):
        idx = sorted_idx[i]
        if class_indices is not None:
            color = class_colors[class_indices[idx]]
            alpha = 0.4
        else:
            color = plt.cm.RdYlGn(1 - norm_dist[idx])
            alpha = 0.6
        ax3.plot([signal_emb[idx, 0], txt_emb[idx, 0]], [signal_emb[idx, 1], txt_emb[idx, 1]],
                 color=color, alpha=alpha, linewidth=0.8, zorder=1)

    ax3.set_title('Image-Text Alignment')
    ax3.set_xlabel('t-SNE 1')
    ax3.set_ylabel('t-SNE 2')
    if class_indices is None:
        ax3.legend()

    # Retrieval Metrics
    ax4 = axes[1, 1]
    i2t_r1 = (i2t_ranks == 1).mean() * 100
    i2t_r5 = (i2t_ranks <= 5).mean() * 100
    i2t_r10 = (i2t_ranks <= 10).mean() * 100
    t2i_r1 = (t2i_ranks == 1).mean() * 100
    t2i_r5 = (t2i_ranks <= 5).mean() * 100
    t2i_r10 = (t2i_ranks <= 10).mean() * 100

    metric_names = ['R@1', 'R@5', 'R@10']
    i2t_vals = [i2t_r1, i2t_r5, i2t_r10]
    t2i_vals = [t2i_r1, t2i_r5, t2i_r10]
    x = np.arange(len(metric_names))
    width = 0.35
    bars1 = ax4.bar(x - width/2, i2t_vals, width, label='I->T', color='steelblue', alpha=0.8)
    bars2 = ax4.bar(x + width/2, t2i_vals, width, label='T->I', color='coral', alpha=0.8)
    ax4.set_xlabel('Metric')
    ax4.set_ylabel('Accuracy (%)')
    ax4.set_title(f'Retrieval Performance (Epoch {epoch})')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metric_names)
    ax4.legend()
    ax4.set_ylim(0, 100)
    ax4.grid(axis='y', alpha=0.3)
    for bar in bars1:
        h = bar.get_height()
        ax4.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax4.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

    if suffix is None:
        suffix = 'test' if epoch == 'test' else 'best'
    tag = {'test': 'Test', 'best': 'Best', 'latest': 'Latest'}.get(suffix, suffix.capitalize())
    fig.suptitle(f'CLIP Visualization ({tag} @ Epoch {epoch})', fontsize=14, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(output_dir, f'clip_visualization_{suffix}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    save_tsne_interactive(signal_emb, txt_emb, epoch, output_dir,
                          texts=texts, class_labels=class_labels,
                          i2t_ranks=i2t_ranks, t2i_ranks=t2i_ranks,
                          suffix=suffix)


def save_tsne_interactive(signal_emb, txt_emb, epoch, output_dir,
                          texts=None, class_labels=None,
                          i2t_ranks=None, t2i_ranks=None,
                          suffix=None):
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    n = len(signal_emb)
    colors_map = {}
    if class_labels is not None:
        unique_classes = sorted(set(class_labels))
        palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                   '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        colors_map = {c: palette[i % len(palette)] for i, c in enumerate(unique_classes)}

    def make_hover(idx, prefix):
        parts = [f"<b>{prefix} #{idx}</b>"]
        if class_labels is not None:
            parts.append(f"Class: {class_labels[idx]}")
        if texts is not None:
            t = str(texts[idx])
            if len(t) > 120:
                t = t[:120] + '...'
            parts.append(f"Text: {t}")
        if i2t_ranks is not None and prefix == 'Signal':
            parts.append(f"I→T rank: {i2t_ranks[idx]}")
        if t2i_ranks is not None and prefix == 'Text':
            parts.append(f"T→I rank: {t2i_ranks[idx]}")
        return '<br>'.join(parts)

    fig = go.Figure()

    if class_labels is not None:
        unique_classes = sorted(set(class_labels))
        for cls in unique_classes:
            mask = [i for i in range(n) if class_labels[i] == cls]
            color = colors_map[cls]
            fig.add_trace(go.Scatter(
                x=signal_emb[mask, 0], y=signal_emb[mask, 1],
                mode='markers', name=f'Signal - {cls}',
                marker=dict(size=6, color=color, opacity=0.7, symbol='circle'),
                hovertext=[make_hover(i, 'Signal') for i in mask],
                hoverinfo='text'
            ))
            fig.add_trace(go.Scatter(
                x=txt_emb[mask, 0], y=txt_emb[mask, 1],
                mode='markers', name=f'Text - {cls}',
                marker=dict(size=6, color=color, opacity=0.7, symbol='diamond'),
                hovertext=[make_hover(i, 'Text') for i in mask],
                hoverinfo='text'
            ))
    else:
        fig.add_trace(go.Scatter(
            x=signal_emb[:, 0], y=signal_emb[:, 1],
            mode='markers', name='Signal',
            marker=dict(size=6, color='#1f77b4', opacity=0.6),
            hovertext=[make_hover(i, 'Signal') for i in range(n)],
            hoverinfo='text'
        ))
        fig.add_trace(go.Scatter(
            x=txt_emb[:, 0], y=txt_emb[:, 1],
            mode='markers', name='Text',
            marker=dict(size=6, color='#d62728', opacity=0.6),
            hovertext=[make_hover(i, 'Text') for i in range(n)],
            hoverinfo='text'
        ))

    if suffix is None:
        suffix = 'test' if epoch == 'test' else 'best'
    tag = {'test': 'Test', 'best': 'Best', 'latest': 'Latest'}.get(suffix, suffix.capitalize())
    title = f't-SNE Embedding ({tag} @ Epoch {epoch})'

    fig.update_layout(
        title=title,
        xaxis_title='t-SNE 1', yaxis_title='t-SNE 2',
        hovermode='closest',
        width=900, height=700,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )

    html_path = os.path.join(output_dir, f'tsne_interactive_{suffix}.html')
    fig.write_html(html_path, include_plotlyjs='cdn')


def plot_clip_losses(log_dir, train_losses, val_losses, val_interval):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = range(1, len(train_losses['loss']) + 1)
    val_epochs = [i * val_interval for i in range(1, len(val_losses) + 1)]

    axes[0].plot(epochs, train_losses['loss'], 'b-', label='Train', linewidth=2)
    if val_losses:
        axes[0].plot(val_epochs, val_losses, 'r-o', label='Val', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_losses['sim_gap'], 'g-', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Gap')
    axes[1].set_title('Similarity Gap')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, train_losses['diag'], 'm-', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Similarity')
    axes[2].set_title('Diagonal Similarity')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'clip_training_curves.png'), dpi=150)
    plt.close()


# ============================================================================
# Training
# ============================================================================

def train_epoch(model, loader, optimizer, criterion, device, scaler, rank, logger, epoch):
    model.train()
    base_model = get_model_base(model)

    if cfg.freeze_signal_encoder and hasattr(base_model, 'signal_encoder'):
        base_model.signal_encoder.eval()
    if cfg.freeze_text_encoder:
        encoder_type = cfg.text_encoder_type.lower()
        if getattr(cfg, 'gradual_unfreeze', False):
            # Partially frozen: set each layer to eval/train based on requires_grad
            for layer in base_model._get_text_layers():
                has_trainable = any(p.requires_grad for p in layer.parameters())
                if not has_trainable:
                    layer.eval()
        elif encoder_type in ['biomedbert', 'pubmedbert', 'medcpt', 'bge-m3']:
            if hasattr(base_model, 'bert_model'):
                base_model.bert_model.eval()
        else:
            if hasattr(base_model, 'clip_model') and hasattr(base_model.clip_model, 'transformer'):
                base_model.clip_model.transformer.eval()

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
        if cfg.log_similarity_stats:
            with torch.no_grad():
                sim_stats = compute_similarity_stats(signal_feats, txt_feats)
                total_sim_gap += sim_stats['sim_gap']
                total_diag += sim_stats['sim_diagonal_mean']

        if rank == 0:
            mean_loss = total_loss / (step + 1)
            pbar.set_postfix({'mean_loss': f'{mean_loss:.4f}', 'scale': f'{logit_scale.item():.2f}'})

    n_steps = len(loader)
    return total_loss / n_steps, total_sim_gap / n_steps if cfg.log_similarity_stats else 0, total_diag / n_steps if cfg.log_similarity_stats else 0


@torch.no_grad()
def validate(model, loader, criterion, device, rank):
    model.eval()
    total_loss = 0
    all_signal_feats = []
    all_txt_feats = []

    pbar = tqdm(loader, desc=f"[GPU {rank}] Validation", disable=(rank != 0))
    for batch in pbar:
        images, texts, emr_tokens = batch
        images = images.to(device)
        if isinstance(texts, dict):
            texts = {k: v.to(device) for k, v in texts.items()}
        else:
            texts = texts.to(device)
        if emr_tokens is not None:
            if isinstance(emr_tokens, dict):
                emr_tokens = {k: v.to(device) for k, v in emr_tokens.items()}
            else:
                emr_tokens = emr_tokens.to(device)

        with torch.amp.autocast('cuda', enabled=cfg.use_amp):
            signal_feats, txt_feats, logit_scale, logit_bias = model(images, texts, emr_tokens)
            loss = criterion(signal_feats, txt_feats, logit_scale, logit_bias)

        total_loss += loss.item()
        all_signal_feats.append(signal_feats.cpu())
        all_txt_feats.append(txt_feats.cpu())

    return total_loss / len(loader), torch.cat(all_signal_feats, dim=0), torch.cat(all_txt_feats, dim=0)


def train(rank=0, world_size=1, config_dict=None, debug_mode=False):
    use_ddp = world_size > 1

    if use_ddp:
        if config_dict is None:
            raise ValueError("config_dict is required for DDP training")
        cfg.load_from_dict(config_dict)
        cfg.debug_mode = debug_mode
        setup_distributed(rank, world_size)

    set_seed(cfg.seed + rank)
    device = torch.device(f'cuda:{rank}')

    if rank == 0:
        os.makedirs(cfg.output_dir, exist_ok=True)

    log_path = os.path.join(cfg.output_dir, cfg.log_file)
    metrics_path = os.path.join(cfg.output_dir, cfg.metrics_csv)
    logger = Logger(log_path, metrics_path, rank=rank, fresh_start=True)

    if rank == 0:
        auto_bs = str(cfg.batch_size).lower() == 'auto' or getattr(cfg, 'auto_batch_size', False)
        logger.log(f"\n{'='*60}")
        logger.log(f"CLIP Training | {world_size} GPU(s)" + (" DDP" if use_ddp else ""))
        logger.log(f"{'='*60}")
        logger.log(f"  Mode: {cfg.data_mode}, Batch: {cfg.batch_size}" + (" (auto)" if auto_bs else "") + (f" x {world_size}" if use_ddp else ""))
        logger.log(f"  Signal: {getattr(cfg, 'encoder_type', 'vit').upper()}, dim={cfg.monai_embed_dim}, patch={cfg.monai_patch_size}, MAE={'Y' if cfg.use_pretrained_signal_encoder else 'N'}")
        logger.log(f"  Text: {cfg.text_encoder_type} ({'FROZEN' if cfg.freeze_text_encoder else 'TRAINABLE'})")
        logger.log(f"  LR: proj={cfg.lr_projection}, text={cfg.lr_text_encoder}, signal={cfg.lr_signal_encoder}")
        logger.log(f"{'='*60}\n")

    if use_ddp:
        if rank == 0:
            model = CLIPModel().to(device)
        dist.barrier()
        if rank != 0:
            model = CLIPModel().to(device)
        dist.barrier()
        model = wrap_model_ddp(model, rank, find_unused_parameters=False)
    else:
        model = CLIPModel().to(device)

    base_model = get_model_base(model)
    tokenizer = base_model.tokenizer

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

    train_ds = MedicalDataset(cfg.excel_file, tokenizer, data_mode=cfg.data_mode, split='train')
    val_ds = MedicalDataset(cfg.excel_file, tokenizer, data_mode=cfg.data_mode, split='val')

    # Auto batch size
    batch_size = cfg.batch_size
    if str(batch_size).lower() == 'auto' or getattr(cfg, 'auto_batch_size', False):
        initial_bs = cfg.batch_size if isinstance(cfg.batch_size, int) else 32
        if rank == 0:
            logger.log(f"[AutoBS] Searching from initial={initial_bs}...")
        batch_size = auto_find_batch_size(
            model, train_ds, collate_fn, initial_bs, device,
            rank=rank, world_size=world_size, use_ddp=use_ddp)
        if rank == 0:
            logger.log(f"[AutoBS] Using batch_size={batch_size}")
    else:
        batch_size = int(batch_size)

    curriculum_sampler = None
    if getattr(cfg, 'curriculum_easy_to_hard', False) and not use_ddp:
        curriculum_sampler = CurriculumSampler(train_ds, train_ds.text_column, cfg.seed)
        if rank == 0:
            logger.log(f"[Curriculum] Easy-to-Hard enabled")

    def _make_loaders(bs):
        if curriculum_sampler and not use_ddp:
            tl = DataLoader(train_ds, batch_size=bs, sampler=curriculum_sampler,
                            num_workers=cfg.num_workers, collate_fn=collate_fn, drop_last=True)
        else:
            tl = create_dataloader(train_ds, batch_size=bs, shuffle=True,
                                   num_workers=cfg.num_workers, collate_fn=collate_fn,
                                   use_ddp=use_ddp, rank=rank, world_size=world_size, drop_last=True)
        vl = create_dataloader(val_ds, batch_size=bs, shuffle=False,
                               num_workers=cfg.num_workers, collate_fn=collate_fn,
                               use_ddp=use_ddp, rank=rank, world_size=world_size)
        return tl, vl

    train_loader, val_loader = _make_loaders(batch_size)
    train_sampler = train_loader.sampler if use_ddp else None

    if rank == 0:
        logger.log(f"Dataset: Train={len(train_ds)}, Val={len(val_ds)}, Batch={batch_size}")

    param_groups = base_model.get_param_groups()
    if rank == 0:
        parts = [f"{pg['name']}={sum(p.numel() for p in pg['params']):,}" for pg in param_groups]
        logger.log(f"  Params: {', '.join(parts)}")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        progress = (epoch - cfg.warmup_epochs) / (cfg.epochs - cfg.warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if cfg.loss_type == 'siglip':
        criterion = SigLipLoss(world_size=world_size, rank=rank)
    else:
        criterion = ClipLoss(world_size=world_size, rank=rank)
    if rank == 0:
        logger.log(f"  Loss: {cfg.loss_type.upper()}")

    scaler = torch.amp.GradScaler('cuda') if cfg.use_amp else None

    swa_model = None
    swa_start = None
    if getattr(cfg, 'use_swa', False):
        swa_model = AveragedModel(model)
        swa_start = int(cfg.epochs * getattr(cfg, 'swa_start_ratio', 0.75))
        if rank == 0:
            logger.log(f"  SWA: ON (start={swa_start+1})")

    start_epoch = 0
    best_val_loss = float('inf')
    prev_n_unfrozen = -1
    train_losses_history = {'loss': [], 'sim_gap': [], 'diag': []}
    val_losses_history = []

    clip_checkpoint = f"{cfg.output_dir}/clip_best.pt"
    if os.path.exists(clip_checkpoint):
        try:
            checkpoint = torch.load(clip_checkpoint, map_location=device, weights_only=False)
            if 'model_state_dict' in checkpoint:
                base_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                base_model.load_state_dict(checkpoint)
            prev_loss = checkpoint.get('best_val_loss', None)
            if rank == 0:
                logger.log(f"  [Init] CLIP ckpt loaded (ep={checkpoint.get('epoch', 0)+1}, prev_val={prev_loss}, best_loss reset to inf)")
        except Exception as e:
            if rank == 0:
                logger.log(f"  [Init] CLIP ckpt failed: {e}")
            load_mae_pretrained_weights(base_model.signal_encoder, cfg, verbose=(rank == 0))
    else:
        mae_checkpoint = f"{cfg.output_dir}/mae_best.pt"
        if os.path.exists(mae_checkpoint):
            if rank == 0:
                logger.log(f"  [Init] MAE weights loaded")
            load_mae_pretrained_weights(base_model.signal_encoder, cfg, verbose=(rank == 0))
        elif rank == 0:
            logger.log(f"  [Init] From scratch")

    if cfg.resume_checkpoint and os.path.exists(cfg.resume_checkpoint):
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
        prev_loss = checkpoint.get('best_val_loss', None)
        if 'scaler_state_dict' in checkpoint and scaler is not None:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        if rank == 0:
            logger.log(f"  [Resume] ep={start_epoch}, prev_val={prev_loss}, best_loss reset to inf")

    for epoch in range(start_epoch, cfg.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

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

        freeze_after = getattr(cfg, 'freeze_text_projection_after', 0)
        if freeze_after > 0 and epoch == freeze_after:
            if hasattr(base_model, 'text_projection'):
                for param in base_model.text_projection.parameters():
                    param.requires_grad = False

        if getattr(cfg, 'gradual_unfreeze', False):
            s = CurriculumScheduler(0.0, 1.0, max(1, cfg.unfreeze_end_epoch - cfg.unfreeze_start_epoch))
            ratio = 0.0 if epoch < cfg.unfreeze_start_epoch else s.get(epoch - cfg.unfreeze_start_epoch)
            n_unfrozen, n_total = base_model.set_text_unfreeze_ratio(ratio)
            curr_log.append(f"txt_unfreeze={n_unfrozen}/{n_total}")
            if n_unfrozen != prev_n_unfrozen:
                prev_n_unfrozen = n_unfrozen
                param_groups = base_model.get_param_groups()
                optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        if rank == 0 and curr_log:
            logger.log(f"  [{', '.join(curr_log)}]")

        try:
            train_loss, train_sim_gap, train_diag = train_epoch(model, train_loader, optimizer, criterion, device, scaler, rank, logger, epoch)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            if 'out of memory' in str(e).lower():
                torch.cuda.empty_cache()
                model.zero_grad(set_to_none=True)
                batch_size = batch_size // 2
                if batch_size < 1:
                    raise RuntimeError("Batch size reduced to 0, cannot continue")
                if rank == 0:
                    logger.log(f"  [OOM] Reducing batch_size to {batch_size}, restarting epoch {epoch}")
                train_loader, val_loader = _make_loaders(batch_size)
                train_sampler = train_loader.sampler if use_ddp else None
                continue
            raise
        scheduler.step()

        if swa_model is not None and epoch >= swa_start:
            swa_model.update_parameters(model)

        if use_ddp:
            train_loss_tensor = torch.tensor(train_loss).to(device)
            dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
            train_loss = train_loss_tensor.item() / world_size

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

                if (epoch + 1) % cfg.compute_retrieval_every_n_epochs == 0:
                    max_samples = min(500, val_signal_feats.size(0))
                    retrieval_metrics = compute_retrieval_metrics(val_signal_feats[:max_samples], val_txt_feats[:max_samples])
                    metrics.update(retrieval_metrics)
                    logger.log(f"  R@1: I2T={retrieval_metrics['i2t_R@1']:.1f}% T2I={retrieval_metrics['t2i_R@1']:.1f}%")

                if cfg.log_feature_variance:
                    metrics.update(compute_feature_stats(val_signal_feats, val_txt_feats))
                if cfg.log_similarity_stats:
                    val_sim_stats = compute_similarity_stats(val_signal_feats[:500], val_txt_feats[:500])
                    metrics['val_sim_gap'] = val_sim_stats['sim_gap']
                    metrics['val_diag'] = val_sim_stats['sim_diagonal_mean']

            logger.log_metrics(epoch + 1, metrics)

            train_losses_history['loss'].append(train_loss)
            train_losses_history['sim_gap'].append(train_sim_gap)
            train_losses_history['diag'].append(train_diag)
            if do_eval:
                val_losses_history.append(val_loss)

            summary = f"[Ep {epoch+1}/{cfg.epochs}] train={train_loss:.4f}"
            if cfg.log_similarity_stats:
                summary += f" gap={train_sim_gap:.4f} diag={train_diag:.4f}"
            if do_eval:
                summary += f" | val={val_loss:.4f}"
            logger.log(summary)

            if do_eval:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_path = f"{cfg.output_dir}/clip_best.pt"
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
                    logger.log(f"  ★ Best saved (val={best_val_loss:.4f})")

                    val_texts = val_ds.get_raw_texts(cfg.tsne_num_samples)
                    val_class_labels = val_ds.get_class_labels(cfg.tsne_num_samples)
                    save_tsne_visualization(val_signal_feats, val_txt_feats, epoch + 1, cfg.output_dir,
                                           texts=val_texts, class_labels=val_class_labels, suffix='best')

                # Always save latest visualization
                val_texts = val_ds.get_raw_texts(cfg.tsne_num_samples)
                val_class_labels = val_ds.get_class_labels(cfg.tsne_num_samples)
                save_tsne_visualization(val_signal_feats, val_txt_feats, epoch + 1, cfg.output_dir,
                                       texts=val_texts, class_labels=val_class_labels, suffix='latest')

            if (epoch + 1) % 5 == 0 or epoch == cfg.epochs - 1:
                plot_clip_losses(cfg.output_dir, train_losses_history, val_losses_history, cfg.eval_every_n_epochs)

        # Synchronize all ranks after validation/saving/plotting (prevents DDP timeout)
        if use_ddp:
            dist.barrier()

    if swa_model is not None and rank == 0:
        logger.log(f"  [SWA] Updating BN & saving...")
        swa_model.cpu()
        model.cpu()
        update_bn(train_loader, swa_model)
        swa_model.to(device)
        model.to(device)
        swa_save_path = f"{cfg.output_dir}/clip_swa.pt"
        torch.save({
            'model_state_dict': swa_model.module.state_dict(),
            'config': {'data_mode': cfg.data_mode, 'text_encoder_type': cfg.text_encoder_type, 'embed_dim': cfg.embed_dim}
        }, swa_save_path)

    # Synchronize all ranks after SWA processing (prevents DDP timeout)
    if use_ddp:
        dist.barrier()

    if rank == 0:
        logger.log(f"\n{'='*60}")
        logger.log(f"CLIP Complete | Best val={best_val_loss:.4f}")
        logger.log(f"{'='*60}\n")

    if use_ddp:
        cleanup_distributed()


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)

    parser = argparse.ArgumentParser(description='CLIP training for N-dimensional medical signals')
    parser.add_argument('config', type=str, help='Path to config YAML file')
    parser.add_argument('--debug', action='store_true', help='Debug mode: use 10%% of data')
    args = parser.parse_args()

    if not args.config.endswith(('.yaml', '.yml')):
        print("Error: Config file must be .yaml or .yml")
        sys.exit(1)

    cfg.load_from_yaml(args.config)
    if args.debug:
        cfg.debug_mode = True
        print("=" * 60)
        print("  DEBUG MODE ENABLED - Using 10% of data")
        print("=" * 60)

    config_name = os.path.splitext(os.path.basename(args.config))[0]
    cfg.output_dir = f"./logs/{config_name}"
    print(f"Output directory: {cfg.output_dir}")

    if not cfg.excel_file:
        print("Error: excel_file is required in config")
        sys.exit(1)

    world_size = torch.cuda.device_count()
    if world_size > 1:
        print(f"Launching DDP training on {world_size} GPUs")
        config_dict = cfg.to_dict()
        mp.spawn(train, args=(world_size, config_dict, cfg.debug_mode), nprocs=world_size, join=True)
    else:
        print("Single GPU detected.")
        train(rank=0, world_size=1, config_dict=None, debug_mode=cfg.debug_mode)
