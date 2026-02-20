import os
import re
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import pandas as pd
from monai.transforms import (
    LoadImage, EnsureChannelFirst, Resize, ScaleIntensity, Compose,
    RandGaussianNoise, RandAdjustContrast, RandGaussianSmooth,
)

from config import cfg


# ============================================================================
# Image Loading & Normalization
# ============================================================================

_image_loader = LoadImage(image_only=True)


def load_image_universal(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")
    img = _image_loader(path)
    if isinstance(img, torch.Tensor):
        img = img.numpy()
    return np.array(img, dtype=np.float32)


def normalize_image(img, mode, hu_min, hu_max):
    if mode == 'hu':
        img = np.clip(img, hu_min, hu_max)
        img = (img - hu_min) / (hu_max - hu_min + 1e-8)
    elif mode == 'minmax':
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img)
    elif mode == 'minmax_clip':
        p1, p99 = np.percentile(img, [1, 99])
        img = np.clip(img, p1, p99)
        if p99 > p1:
            img = (img - p1) / (p99 - p1)
        else:
            img = np.zeros_like(img)
    elif mode == 'zscore':
        mean, std = img.mean(), img.std()
        if std > 1e-8:
            img = (img - mean) / std
        else:
            img = img - mean
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")
    return img


# ============================================================================
# Preprocessing
# ============================================================================

def preprocess_3d_volume(img, target_depth=None, target_height=None, target_width=None,
                         norm_mode=None, hu_min=None, hu_max=None, hu_windows=None):
    """Preprocess a 3D volume with optional multi-window HU normalization.

    Args:
        hu_windows: list of [min, max] pairs, e.g. [[0,80],[-20,180],[-800,2000]].
                    If provided, creates one channel per window → output shape (N_windows, D, H, W).
                    If None, falls back to single hu_min/hu_max → output shape (D, H, W).
    """
    if target_depth is None:
        target_depth = cfg.target_depth
    if target_height is None:
        target_height = cfg.target_height
    if target_width is None:
        target_width = cfg.target_width
    if norm_mode is None:
        norm_mode = cfg.norm_mode
    if hu_min is None:
        hu_min = cfg.hu_min
    if hu_max is None:
        hu_max = cfg.hu_max

    if img.ndim == 3:
        if img.shape[2] < img.shape[0] and img.shape[2] < img.shape[1]:
            img = np.transpose(img, (2, 0, 1))

    # --- Multi-window or single normalization ---
    use_multi_window = (hu_windows is not None and len(hu_windows) > 1
                        and norm_mode == 'hu')
    if use_multi_window:
        # Apply each HU window separately → list of normalized volumes
        channels = []
        for w_min, w_max in hu_windows:
            channels.append(normalize_image(img.copy(), mode='hu',
                                            hu_min=w_min, hu_max=w_max))
        img_multi = np.stack(channels, axis=0)  # (N_windows, D, H, W)
    else:
        # Single window (backward compatible)
        if hu_windows is not None and len(hu_windows) == 1:
            hu_min, hu_max = hu_windows[0]
        img_multi = normalize_image(img, mode=norm_mode, hu_min=hu_min,
                                    hu_max=hu_max)[np.newaxis]  # (1, D, H, W)

    # --- Depth resampling ---
    n_ch, current_depth = img_multi.shape[0], img_multi.shape[1]
    if current_depth > target_depth:
        indices = np.linspace(0, current_depth - 1, target_depth).astype(int)
        img_multi = img_multi[:, indices]
    elif current_depth < target_depth:
        pad_width = target_depth - current_depth
        img_multi = np.pad(img_multi,
                           ((0, 0), (0, pad_width), (0, 0), (0, 0)),
                           mode='constant')

    # --- Resize H×W per-slice (bilinear) ---
    # Reshape (N_ch, D, H, W) → (N_ch*D, 1, H, W) for batch interpolation
    img_tensor = torch.from_numpy(img_multi).float()
    n_ch, D = img_tensor.shape[0], img_tensor.shape[1]
    img_tensor = img_tensor.reshape(n_ch * D, 1, img_tensor.shape[2], img_tensor.shape[3])
    img_tensor = F.interpolate(img_tensor, size=(target_height, target_width),
                               mode='bilinear', align_corners=False)
    img_tensor = img_tensor.reshape(n_ch, D, target_height, target_width)

    if not use_multi_window:
        return img_tensor.squeeze(0).numpy()  # (D, H, W) — backward compatible
    return img_tensor.numpy()  # (N_windows, D, H, W)


def preprocess_2d_image(img, target_size=None):
    if target_size is None:
        if len(cfg.input_size) == 3:
            target_h, target_w = cfg.input_size[1], cfg.input_size[2]
        elif len(cfg.input_size) == 2:
            target_h, target_w = cfg.input_size[0], cfg.input_size[1]
        else:
            target_h = target_w = cfg.input_size[0]
    elif isinstance(target_size, (list, tuple)):
        if len(target_size) >= 2:
            target_h, target_w = target_size[-2], target_size[-1]
        else:
            target_h = target_w = target_size[0]
    else:
        target_h = target_w = int(target_size)

    if img.ndim == 2:
        img = np.expand_dims(img, axis=0)
    elif img.ndim == 3:
        if img.shape[0] not in [1, 3, 4]:
            img = np.transpose(img, (2, 0, 1))

    img = normalize_image(img, mode=cfg.norm_mode, hu_min=cfg.hu_min, hu_max=cfg.hu_max)

    img_tensor = torch.from_numpy(img).float().unsqueeze(0)
    img_tensor = F.interpolate(img_tensor, size=(target_h, target_w),
                               mode='bilinear', align_corners=False).squeeze(0)

    if img_tensor.shape[0] == 1:
        img_tensor = img_tensor.repeat(3, 1, 1)
    elif img_tensor.shape[0] == 4:
        img_tensor = img_tensor[:3]

    return img_tensor


def preprocess_1d_signal(img, target_length=None):
    if target_length is None:
        target_length = cfg.signal_length

    if img.ndim == 1:
        img = np.expand_dims(img, axis=0)
    elif img.ndim == 2:
        if img.shape[0] <= 16 and img.shape[1] > 16:
            pass
        elif img.shape[1] <= 16 and img.shape[0] > 16:
            img = img.T
        else:
            if img.shape[0] == cfg.input_channels:
                pass
            elif img.shape[1] == cfg.input_channels:
                img = img.T
            elif img.shape[0] < img.shape[1]:
                pass
            else:
                img = img.T

    # Ensure channel count matches cfg.input_channels
    target_ch = cfg.input_channels
    if img.shape[0] > target_ch:
        img = img[:target_ch]
    elif img.shape[0] < target_ch:
        pad = np.zeros((target_ch - img.shape[0], img.shape[1]), dtype=img.dtype)
        img = np.concatenate([img, pad], axis=0)

    img = normalize_image(img, mode=cfg.norm_mode, hu_min=cfg.hu_min, hu_max=cfg.hu_max)
    img_tensor = torch.from_numpy(img).float()

    if target_length is not None and img_tensor.shape[1] != target_length:
        img_tensor = F.interpolate(img_tensor.unsqueeze(0), size=target_length,
                                   mode='linear', align_corners=False).squeeze(0)
    return img_tensor


def preprocess_text(text):
    if not text or len(str(text).strip()) == 0:
        return "No significant findings"
    text = str(text).strip()
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    text = ' '.join(text.split())
    return text if text else "No significant findings"


# ============================================================================
# Text Augmentation
# ============================================================================

class TextAugmentation:
    PUNCTUATION = ['.', ',', '!', '?', ';', ':']

    def __init__(self, prob=0.3, aeda_prob=0.34, aeda_ratio=0.1,
                 sent_drop_prob=0.3, sent_shuffle_prob=0.33):
        self.prob = prob
        self.aeda_prob = aeda_prob
        self.aeda_ratio = aeda_ratio
        self.sent_drop_prob = sent_drop_prob
        self.sent_shuffle_prob = sent_shuffle_prob

    def __call__(self, text):
        if not text or len(text.strip()) == 0:
            return text
        if np.random.random() > self.prob:
            return text
        rand = np.random.random()
        if rand < self.aeda_prob:
            return self._aeda(text)
        elif rand < self.aeda_prob + self.sent_shuffle_prob:
            return self._sentence_shuffle(text)
        else:
            return self._sentence_dropout(text)

    def _aeda(self, text):
        words = text.split()
        if len(words) <= 1:
            return text
        n_insert = max(1, int(len(words) * self.aeda_ratio))
        positions = np.random.choice(len(words) - 1, size=min(n_insert, len(words) - 1), replace=False)
        positions = sorted(positions, reverse=True)
        for pos in positions:
            punct = np.random.choice(self.PUNCTUATION)
            words[pos] = words[pos] + punct
        return ' '.join(words)

    def _sentence_dropout(self, text):
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        if len(sentences) <= 1:
            return self._aeda(text)
        kept_sentences = []
        for sent in sentences[:-1]:
            if np.random.random() > self.sent_drop_prob:
                kept_sentences.append(sent)
        kept_sentences.append(sentences[-1])
        if len(kept_sentences) == 1 and len(sentences) > 1:
            idx = np.random.randint(0, len(sentences) - 1)
            kept_sentences.insert(0, sentences[idx])
        return ' '.join(kept_sentences)

    def _sentence_shuffle(self, text):
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        if len(sentences) <= 1:
            return self._aeda(text)
        shuffled = sentences.copy()
        np.random.shuffle(shuffled)
        return ' '.join(shuffled)


# ============================================================================
# MedicalDataset
# ============================================================================

class MedicalDataset(Dataset):
    def __init__(self, excel_path, tokenizer, data_mode='3d', split='train', require_text=True):
        self.data = pd.read_excel(excel_path, engine='openpyxl')
        self.text_column = cfg.text_column
        self.path_column = getattr(cfg, 'signal_path_column', None) or getattr(cfg, 'image_column', 'path')
        self.require_text = require_text

        self.emr_column = getattr(cfg, 'emr_column', None)
        self.use_emr_fusion = getattr(cfg, 'use_emr_fusion', False) and self.emr_column is not None and require_text

        if require_text:
            required_cols = [self.text_column, self.path_column]
            if self.use_emr_fusion:
                required_cols.append(self.emr_column)
            self.data = self.data.dropna(subset=required_cols)
            self.data = self.data[self.data[self.text_column].str.strip() != '']
            if self.use_emr_fusion:
                self.data = self.data[self.data[self.emr_column].str.strip() != '']
        else:
            self.data = self.data.dropna(subset=[self.path_column])

        if 'split' in self.data.columns:
            self.data = self.data[self.data['split'] == split]
        else:
            raise ValueError("Excel file must have 'split' column with values: 'train', 'val', 'test'")

        if cfg.debug_mode:
            n_samples = max(1, int(len(self.data) * cfg.debug_data_fraction))
            self.data = self.data.sample(n=n_samples, random_state=cfg.seed)
            print(f"  [DEBUG MODE] Using {n_samples} samples ({cfg.debug_data_fraction*100:.0f}% of data)")

        self.data = self.data.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.data_mode = data_mode
        self.data_root = getattr(cfg, 'data_root', None) or getattr(cfg, 'image_root', '') or ''
        self.split = split

        # Cache config values for DDP worker processes (workers may not have cfg loaded)
        self._target_depth = cfg.target_depth
        self._target_height = cfg.target_height
        self._target_width = cfg.target_width
        self._norm_mode = cfg.norm_mode
        self._hu_min = cfg.hu_min
        self._hu_max = cfg.hu_max
        self._hu_windows = cfg.hu_windows       # list of [min,max] pairs
        self._num_hu_windows = cfg.num_hu_windows
        self._signal_length = cfg.signal_length
        self._input_channels = cfg.input_channels
        self._aug_noise_prob = cfg.aug_noise_prob
        self._aug_noise_std = cfg.aug_noise_std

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

        mode_str = "CLIP (text required)" if require_text else "MAE (images only)"
        print(f"Dataset ({split}, {mode_str}): {len(self.data)} samples, data_mode: {data_mode}")
        if self.use_augmentation:
            print(f"  Signal Augmentation: ON (noise={cfg.aug_noise_prob}, contrast={cfg.aug_contrast_prob}, smooth={cfg.aug_smooth_prob})")
        if self.use_text_augmentation:
            print(f"  Text Augmentation: ON (prob={cfg.text_aug_prob})")
        if self.data_root:
            print(f"  Data root: {self.data_root}")
        if self.use_emr_fusion:
            print(f"  EMR Fusion: ON (column={self.emr_column})")

    def __len__(self):
        return len(self.data)

    def _get_signal_path(self, row):
        path = row[self.path_column]
        if self.data_root and not os.path.isabs(path):
            path = os.path.join(self.data_root, path)
        return path

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        signal_path = self._get_signal_path(row)

        text = None
        if self.require_text:
            text = preprocess_text(row[self.text_column])
            if self.text_augment is not None:
                text = self.text_augment(text)

        if self.data_mode == '3d':
            img_np = load_image_universal(signal_path)
            img_np = preprocess_3d_volume(
                img_np,
                target_depth=self._target_depth,
                target_height=self._target_height,
                target_width=self._target_width,
                norm_mode=self._norm_mode,
                hu_min=self._hu_min,
                hu_max=self._hu_max,
                hu_windows=self._hu_windows if self._num_hu_windows > 1 else None,
            )
            if self._num_hu_windows > 1:
                img_tensor = torch.from_numpy(img_np).float()
            else:
                img_tensor = torch.from_numpy(img_np).float().unsqueeze(0)
            if self.augment is not None:
                img_tensor = self.augment(img_tensor)

        elif self.data_mode == '2d':
            img_np = load_image_universal(signal_path)
            if img_np.ndim == 3 and img_np.shape[2] > 4:
                img_np = np.transpose(img_np, (2, 0, 1))
                middle_idx = img_np.shape[0] // 2
                img_np = img_np[middle_idx]
            img_tensor = preprocess_2d_image(img_np)
            if self.augment is not None:
                img_tensor = self.augment(img_tensor.unsqueeze(0)).squeeze(0)

        elif self.data_mode == '1d':
            img_np = load_image_universal(signal_path)
            img_tensor = preprocess_1d_signal(img_np, self._signal_length)
            if self.augment is not None and self._aug_noise_prob > 0:
                if np.random.random() < self._aug_noise_prob:
                    noise = torch.randn_like(img_tensor) * self._aug_noise_std
                    img_tensor = img_tensor + noise
        else:
            raise ValueError(f"Unknown data_mode: {self.data_mode}")

        text_tokens = None
        emr_tokens = None

        if self.require_text and text is not None:
            tokenized = self.tokenizer(text)
            if hasattr(tokenized, 'items'):
                text_tokens = {k: v.squeeze(0) for k, v in tokenized.items()}
            else:
                text_tokens = tokenized[0]

            if self.use_emr_fusion:
                emr_text = preprocess_text(row[self.emr_column])
                if self.text_augment is not None:
                    emr_text = self.text_augment(emr_text)
                emr_tokenized = self.tokenizer(emr_text)
                if hasattr(emr_tokenized, 'items'):
                    emr_tokens = {k: v.squeeze(0) for k, v in emr_tokenized.items()}
                else:
                    emr_tokens = emr_tokenized[0]

        return img_tensor, text_tokens, emr_tokens

    def get_raw_texts(self, n_samples=None):
        if n_samples is None:
            n_samples = len(self.data)
        n_samples = min(n_samples, len(self.data))
        return [preprocess_text(self.data.iloc[i][self.text_column]) for i in range(n_samples)]

    def get_class_labels(self, n_samples=None):
        class_col = getattr(cfg, 'class_column', None)
        if class_col is None or class_col not in self.data.columns:
            return None
        if n_samples is None:
            n_samples = len(self.data)
        n_samples = min(n_samples, len(self.data))
        labels = []
        for i in range(n_samples):
            v = self.data.iloc[i][class_col]
            if pd.isna(v):
                labels.append("Unknown")
            else:
                labels.append(str(v))
        return labels


def collate_fn(batch):
    images, texts, emrs = zip(*batch)
    images = torch.stack(images, dim=0)

    if isinstance(texts[0], dict):
        text_batch = {}
        for key in texts[0].keys():
            text_batch[key] = torch.stack([t[key] for t in texts], dim=0)
    else:
        text_batch = torch.stack(texts, dim=0)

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
# MAE Dataset
# ============================================================================

class DummyTokenizer:
    def __call__(self, text):
        return torch.zeros(1)


class MAEDataset(Dataset):
    def __init__(self, base_dataset, masking=None):
        self.base_dataset = base_dataset
        self.masking = masking

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        result = self.base_dataset[idx]
        signal = result[0]

        row = self.base_dataset.data.iloc[idx]
        signal_path = self.base_dataset._get_signal_path(row)

        gt_signal = signal.clone()

        if self.masking is not None:
            masked_signal = self.masking(signal)
            signal_2 = self.masking(signal)
        else:
            masked_signal = signal.clone()
            signal_2 = signal.clone()

        return gt_signal, masked_signal, signal_2, signal_path


def mae_collate_fn(batch):
    gt_signals, masked_signals, signals_2, signal_paths = zip(*batch)
    return (
        torch.stack(gt_signals, dim=0),
        torch.stack(masked_signals, dim=0),
        torch.stack(signals_2, dim=0),
        signal_paths,
    )
