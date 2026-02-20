# -*- coding: utf-8 -*-
"""
MAE (Masked Autoencoder) Pretraining for Signal/Image Encoder.

Supports 1D/2D/3D data modes with patch-wise masking (like original MAE paper).
Supports both single GPU and multi-GPU (DDP) training.

Signal encoders (encoder_type in config):
- 'vit': MONAI ViTAutoEnc (default)
- 'hiera': HieraAutoEnc (Hierarchical Vision Transformer)

Usage:
  Single GPU: python train_mae.py config.yaml [--debug]
  Multi GPU:  CUDA_VISIBLE_DEVICES=0,1 python train_mae.py config.yaml
Output: logs/{config_name}/mae_encoder.pt, mae_best.pt
""" 
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime

# Threading settings
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'

from monai.losses import ContrastiveLoss

# Import from train_clip (dataset and config)
from train_clip import cfg, MedicalDataset

# Import from models (shared components)
from models import (
    build_signal_encoder,
    build_mae_masking,
    PatchMasking,
)

# Import common utilities (DDP, DataLoader, etc.)
from utils import (
    setup_distributed, cleanup_distributed, wrap_model_ddp,
    create_dataloader, set_seed, get_device, get_model_base,
    Logger, is_main_process
)


# ============================================================================
# MAE Dataset Wrapper
# ============================================================================

class MAEDataset(torch.utils.data.Dataset):
    """
    Wrapper for MedicalDataset that returns signal triplets for MAE training.
    Uses patch-wise masking like original MAE paper.

    Data flow:
        1. MedicalDataset loads raw signal and applies preprocessing (normalization, etc.)
        2. MAEDataset clones the preprocessed signal as ground truth
        3. MAEDataset applies patch masking to create masked views

    This ensures MAE uses the exact same preprocessing as CLIP training.

    Returns:
        - gt_signal: preprocessed signal (reconstruction target)
        - masked_signal: signal with random patches masked (model input)
        - signal_2: differently masked signal (for contrastive loss)
        - signal_path: original file path (for 3D nifti saving)
    """
    def __init__(self, base_dataset, masking=None):
        """
        Args:
            base_dataset: MedicalDataset instance (already handles preprocessing)
            masking: PatchMasking instance (or None for no masking)
        """
        self.base_dataset = base_dataset
        self.masking = masking

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        # MedicalDataset returns (signal, text_tokens, emr_tokens)
        # signal is already preprocessed (normalized, resized, etc.)
        # We only need the signal for MAE, ignore text and emr
        result = self.base_dataset[idx]
        signal = result[0]  # First element is always signal

        # Get original file path for 3D nifti saving
        row = self.base_dataset.data.iloc[idx]
        signal_path = self.base_dataset._get_signal_path(row)

        # gt_signal: clone of preprocessed signal (reconstruction target)
        gt_signal = signal.clone()

        if self.masking is not None:
            # Apply independent masking to create two views
            masked_signal = self.masking(signal)
            signal_2 = self.masking(signal)
        else:
            masked_signal = signal.clone()
            signal_2 = signal.clone()

        return gt_signal, masked_signal, signal_2, signal_path


def mae_collate_fn(batch):
    """Collate function for MAE dataset."""
    gt_signals, masked_signals, signals_2, signal_paths = zip(*batch)
    return (
        torch.stack(gt_signals, dim=0),
        torch.stack(masked_signals, dim=0),
        torch.stack(signals_2, dim=0),
        signal_paths,  # tuple of paths
    )


# ============================================================================
# Dummy Tokenizer (must be at module level for pickle/DDP compatibility)
# ============================================================================

class DummyTokenizer:
    """Dummy tokenizer for MAE training (text not used)."""
    def __call__(self, text):
        return torch.zeros(1)


# ============================================================================
# 3D NIfTI Saving for Best Validation Sample
# ============================================================================

def save_best_val_nifti(gt_signal, masked_signal, recon, signal_path, log_dir):
    """
    Save original, augmented(masked), and reconstructed volumes as nii.gz.
    Preserves original affine from the source file for correct spacing/orientation.

    Args:
        gt_signal: Ground truth tensor (C, D, H, W) or (D, H, W)
        masked_signal: Masked input tensor
        recon: Reconstructed tensor from model
        signal_path: Original nii.gz file path
        log_dir: Output directory
    """
    try:
        # Load original to get affine (spacing/orientation info)
        orig_nii = nib.load(signal_path)
        affine = orig_nii.affine
        orig_shape = orig_nii.shape  # (H, W, D) in NIfTI convention

        # Convert tensors to numpy
        gt_np = gt_signal.squeeze().cpu().numpy()      # (D, H, W)
        masked_np = masked_signal.squeeze().cpu().numpy()
        recon_np = recon.squeeze().cpu().numpy()

        # Resize to original shape using trilinear interpolation
        def resize_to_original(arr, target_shape):
            """Resize (D, H, W) array to target NIfTI shape (H, W, D)."""
            # arr is (D, H, W), target is (H, W, D) in NIfTI
            target_dhw = (target_shape[2], target_shape[0], target_shape[1])  # (D, H, W)
            arr_tensor = torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0)
            resized = F.interpolate(arr_tensor, size=target_dhw, mode='trilinear', align_corners=False)
            resized_np = resized.squeeze().numpy()  # (D, H, W)
            # Transpose to NIfTI convention (H, W, D)
            return resized_np.transpose(1, 2, 0)

        gt_nifti = resize_to_original(gt_np, orig_shape)
        masked_nifti = resize_to_original(masked_np, orig_shape)
        recon_nifti = resize_to_original(recon_np, orig_shape)

        # Create output directory
        out_dir = os.path.join(log_dir, 'best_val_samples')
        os.makedirs(out_dir, exist_ok=True)

        # Base filename
        base = os.path.basename(signal_path).replace('.nii.gz', '').replace('.nii', '')

        # Save as NIfTI with original affine
        nib.save(nib.Nifti1Image(gt_nifti.astype(np.float32), affine),
                 os.path.join(out_dir, f'{base}_original.nii.gz'))
        nib.save(nib.Nifti1Image(masked_nifti.astype(np.float32), affine),
                 os.path.join(out_dir, f'{base}_masked.nii.gz'))
        nib.save(nib.Nifti1Image(recon_nifti.astype(np.float32), affine),
                 os.path.join(out_dir, f'{base}_reconstructed.nii.gz'))

        return True
    except Exception as e:
        print(f"  Warning: Failed to save nifti: {e}")
        return False


# ============================================================================
# Loss Functions
# ============================================================================

def frequency_loss(pred, target, dim=1):
    """Frequency domain loss using FFT.

    Supports 1D (time-series), 2D (images), and 3D (volumes).
    """
    with torch.amp.autocast('cuda', enabled=False):
        pred_fp32 = pred.float()
        target_fp32 = target.float()

        if dim == 1:
            # 1D: FFT along last dimension (time axis)
            pred_fft = torch.fft.rfft(pred_fp32, dim=-1)
            target_fft = torch.fft.rfft(target_fp32, dim=-1)
        elif dim == 2:
            # 2D: 2D FFT on spatial dimensions (H, W)
            pred_fft = torch.fft.rfft2(pred_fp32)
            target_fft = torch.fft.rfft2(target_fp32)
        elif dim == 3:
            # 3D: 3D FFT on spatial dimensions (D, H, W)
            pred_fft = torch.fft.rfftn(pred_fp32, dim=(-3, -2, -1))
            target_fft = torch.fft.rfftn(target_fp32, dim=(-3, -2, -1))
        else:
            return torch.tensor(0.0, device=pred.device)

        # Magnitude spectrum loss
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        return nn.functional.l1_loss(pred_mag, target_mag)


class LossScaleNormalizer:
    """
    Loss Scale Normalization for automatic loss weight balancing.

    Normalizes losses by their running mean so all losses contribute equally.
    Works with AMP (no gradient computation required).

    Key idea: Instead of computing gradient norms (expensive, AMP-incompatible),
    we normalize loss magnitudes directly. This achieves similar balancing effect
    with zero overhead.
    """

    def __init__(self, num_losses, momentum=0.99, eps=1e-8):
        """
        Args:
            num_losses: Number of losses to balance
            momentum: EMA momentum for running loss means (higher = more stable)
            eps: Small constant for numerical stability
        """
        self.num_losses = num_losses
        self.momentum = momentum
        self.eps = eps

        # Running average of loss magnitudes
        self.running_means = [1.0] * num_losses
        self.initialized = False

    def get_scale_factors(self, losses):
        """
        Compute scale factors based on loss magnitudes.

        Args:
            losses: List of loss tensors [recon, cont, freq, cos]

        Returns:
            Scale factors that normalize loss magnitudes (larger loss → smaller scale)
        """
        # Get current loss values
        loss_vals = []
        for loss in losses:
            val = loss.detach().item() if loss.requires_grad else 0.0
            loss_vals.append(max(val, self.eps))

        # Update running means
        if not self.initialized:
            self.running_means = loss_vals.copy()
            self.initialized = True
        else:
            for i in range(self.num_losses):
                self.running_means[i] = (
                    self.momentum * self.running_means[i] +
                    (1 - self.momentum) * loss_vals[i]
                )

        # Compute scale factors: inverse of running mean (larger loss → smaller scale)
        avg_mean = sum(self.running_means) / self.num_losses
        scale_factors = [avg_mean / (m + self.eps) for m in self.running_means]

        return scale_factors

    def get_stats(self):
        """Return current loss scale statistics for logging."""
        return {
            'loss_scale_recon': self.running_means[0],
            'loss_scale_cont': self.running_means[1],
            'loss_scale_freq': self.running_means[2],
            'loss_scale_cos': self.running_means[3],
        }


# ============================================================================
# Visualization
# ============================================================================

def plot_mae_losses(log_dir, train_losses, val_losses, val_interval):
    """Plot training and validation losses."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))

    epochs = range(1, len(train_losses['total']) + 1)
    val_epochs = [i * val_interval for i in range(1, len(val_losses) + 1)]

    # Total loss
    axes[0].plot(epochs, train_losses['total'], 'b-', label='Train', linewidth=2)
    axes[0].plot(val_epochs, val_losses, 'r-o', label='Val', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Reconstruction loss
    axes[1].plot(epochs, train_losses['recon'], 'g-', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Reconstruction Loss')
    axes[1].grid(True, alpha=0.3)

    # Contrastive loss
    axes[2].plot(epochs, train_losses['contrastive'], 'm-', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Loss')
    axes[2].set_title('Contrastive Loss')
    axes[2].grid(True, alpha=0.3)

    # Frequency loss
    axes[3].plot(epochs, train_losses['freq'], 'c-', linewidth=2)
    axes[3].set_xlabel('Epoch')
    axes[3].set_ylabel('Loss')
    axes[3].set_title('Frequency Loss')
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'mae_training_curves.png'), dpi=150)
    plt.close()


def visualize_reconstruction(model, val_loader, masking, device, log_dir, epoch, dim=1):
    """Visualize original vs reconstructed signals.

    Args:
        dim: spatial dimensions (1=time-series, 2=2D image, 3=3D volume)
    """
    model.eval()
    with torch.no_grad():
        gt_signal, _, _, _ = next(iter(val_loader))
        gt_signal = gt_signal[:4]

        # Apply masking for visualization
        masked_signals = []
        for i in range(gt_signal.shape[0]):
            masked_signals.append(masking(gt_signal[i]))
        masked_signal = torch.stack(masked_signals, dim=0)

        gt_signal = gt_signal.to(device)
        masked_signal = masked_signal.to(device)

        recon, _ = model(masked_signal)

        # Adjust figure size based on dimension
        if dim == 2:
            fig, axes = plt.subplots(4, 3, figsize=(12, 16))
        else:
            fig, axes = plt.subplots(4, 3, figsize=(15, 12))

        for i in range(4):
            # Extract visualization data
            if dim == 1:
                # 1D: plot as waveform
                gt_vis = gt_signal[i, 0].cpu().numpy()
                masked_vis = masked_signal[i, 0].cpu().numpy()
                recon_vis = recon[i, 0].cpu().numpy()
            elif dim == 2:
                # 2D: handle both grayscale and RGB
                num_channels = gt_signal.shape[1]
                if num_channels == 3:
                    # RGB: transpose from (C, H, W) to (H, W, C)
                    gt_vis = gt_signal[i].permute(1, 2, 0).cpu().numpy()
                    masked_vis = masked_signal[i].permute(1, 2, 0).cpu().numpy()
                    recon_vis = recon[i].permute(1, 2, 0).cpu().numpy()
                    # Clip to [0, 1] for display
                    gt_vis = np.clip(gt_vis, 0, 1)
                    masked_vis = np.clip(masked_vis, 0, 1)
                    recon_vis = np.clip(recon_vis, 0, 1)
                    gt_vis = np.transpose(gt_vis, (1, 0, 2))
                    masked_vis = np.transpose(masked_vis, (1, 0, 2))
                    recon_vis = np.transpose(recon_vis, (1, 0, 2))
                else:
                    # Grayscale: use first channel
                    gt_vis = gt_signal[i, 0].cpu().numpy()
                    masked_vis = masked_signal[i, 0].cpu().numpy()
                    recon_vis = recon[i, 0].cpu().numpy()
                    # Fix 90-degree rotation for grayscale
                    gt_vis = np.rot90(gt_vis, k=1)
                    masked_vis = np.rot90(masked_vis, k=1)
                    recon_vis = np.rot90(recon_vis, k=1)
            else:
                # 3D: take middle slice along depth axis
                mid_slice = gt_signal.shape[2] // 2
                gt_vis = gt_signal[i, 0, mid_slice].cpu().numpy()
                masked_vis = masked_signal[i, 0, mid_slice].cpu().numpy()
                recon_vis = recon[i, 0, mid_slice].cpu().numpy()

            # Determine colormap (None for RGB, 'gray' for grayscale)
            cmap = None if (dim == 2 and gt_vis.ndim == 3) else 'gray'

            # Original
            if dim == 1:
                axes[i, 0].plot(gt_vis)
            else:
                axes[i, 0].imshow(gt_vis, cmap=cmap)
            axes[i, 0].set_title('Original' if i == 0 else '')
            axes[i, 0].axis('off' if dim != 1 else 'on')

            # Masked
            if dim == 1:
                axes[i, 1].plot(masked_vis)
            else:
                axes[i, 1].imshow(masked_vis, cmap=cmap)
            axes[i, 1].set_title('Masked Input' if i == 0 else '')
            axes[i, 1].axis('off' if dim != 1 else 'on')

            # Reconstructed
            if dim == 1:
                axes[i, 2].plot(recon_vis)
            else:
                axes[i, 2].imshow(recon_vis, cmap=cmap)
            axes[i, 2].set_title('Reconstructed' if i == 0 else '')
            axes[i, 2].axis('off' if dim != 1 else 'on')

        plt.tight_layout()
        plt.savefig(os.path.join(log_dir, f'mae_reconstruction_epoch{epoch}.png'), dpi=150)
        plt.close()


# ============================================================================
# Training
# ============================================================================

def train(rank=0, world_size=1, config_path=None, debug_mode=False):
    """
    Main MAE training function with DDP support.

    Args:
        rank: Process rank (0 for single GPU or main process)
        world_size: Total number of GPUs
        config_path: Path to config YAML file
        debug_mode: Enable debug mode (10% of data)
    """
    use_ddp = world_size > 1

    # For DDP, each process must load config
    if use_ddp:
        if config_path is None:
            raise ValueError("config_path is required for DDP training")
        cfg.load_from_yaml(config_path)
        setup_distributed(rank, world_size)
    elif config_path is not None:
        cfg.load_from_yaml(config_path)

    if debug_mode:
        cfg.debug_mode = True
        cfg.debug_data_fraction = 0.1

    # Device
    device = get_device(rank)
    set_seed(cfg.seed + rank)

    if is_main_process(rank):
        print("\n" + "=" * 60)
        print("MAE Pretraining" + (" with DDP" if use_ddp else ""))
        print(f"Config: {config_path}")
        if use_ddp:
            print(f"GPUs: {world_size}")
        print("=" * 60)

    # MAE-specific hyperparameters (with defaults)
    mae_epochs = getattr(cfg, 'mae_epochs', cfg.epochs)
    mae_batch_size = getattr(cfg, 'mae_batch_size', cfg.batch_size)
    mae_lr = getattr(cfg, 'mae_lr', 1e-4)
    mae_warmup_epochs = getattr(cfg, 'mae_warmup_epochs', 5)
    mae_val_interval = getattr(cfg, 'mae_val_interval', 5)

    # Loss weights
    recon_weight = getattr(cfg, 'mae_recon_weight', 1.0)
    contrastive_weight = getattr(cfg, 'mae_contrastive_weight', 0.1)
    freq_weight = getattr(cfg, 'mae_freq_weight', 0.1)
    cosine_weight = getattr(cfg, 'mae_cosine_weight', 0.1)  # Cosine similarity loss

    # Loss Scale Normalization for automatic loss weight balancing (AMP compatible)
    use_loss_norm = getattr(cfg, 'mae_use_loss_norm', False)
    loss_norm_momentum = getattr(cfg, 'mae_loss_norm_momentum', 0.99)

    # Curriculum Masking: gradually increase mask ratio during training
    use_curriculum = getattr(cfg, 'mae_curriculum_masking', False)
    mask_ratio_start = getattr(cfg, 'mae_mask_ratio_start', 0.5)
    mask_ratio_end = getattr(cfg, 'mae_mask_ratio_end', 0.75)

    # Determine dimension from data_mode
    data_mode = cfg.data_mode
    if data_mode == '1d':
        dim = 1
    elif data_mode == '2d':
        dim = 2
    elif data_mode == '3d':
        dim = 3
    else:
        raise ValueError(f"Unknown data_mode: {data_mode}. Supported: 1d, 2d, 3d")

    # Patch size - support both int and list/tuple (anisotropic)
    def get_patch_size_tuple(spatial_dims):
        """Get patch_size as tuple for given spatial dimensions."""
        ps = cfg.monai_patch_size
        if isinstance(ps, (list, tuple)):
            if len(ps) == spatial_dims:
                return tuple(ps)
            elif len(ps) == 1:
                return tuple(ps * spatial_dims)
            else:
                raise ValueError(f"patch_size {ps} doesn't match spatial_dims={spatial_dims}")
        else:
            return tuple([ps] * spatial_dims)

    patch_size_tuple = get_patch_size_tuple(dim)
    patch_size = patch_size_tuple[0] if len(set(patch_size_tuple)) == 1 else patch_size_tuple

    # Calculate number of patches based on dimension
    if dim == 1:
        num_patches = cfg.signal_length // patch_size_tuple[0]
    else:
        input_size = cfg.input_size
        num_patches = 1
        for i, s in enumerate(input_size):
            num_patches *= (s // patch_size_tuple[i])

    # Masking config
    mask_ratio = getattr(cfg, 'mae_mask_ratio', 0.4)
    # Override with curriculum start ratio if enabled
    if use_curriculum:
        mask_ratio = mask_ratio_start
    num_holes = int(num_patches * mask_ratio)

    if is_main_process(rank):
        print(f"\n[MAE Config]")
        print(f"  Epochs: {mae_epochs}")
        print(f"  Batch size: {mae_batch_size}")
        print(f"  Learning rate: {mae_lr}")
        print(f"  Warmup epochs: {mae_warmup_epochs}")
        print(f"  Data mode: {data_mode} (dim={dim})")
        print(f"  Patch size: {patch_size} ({num_patches} patches)")
        if use_curriculum:
            print(f"  Curriculum Masking: {mask_ratio_start*100:.0f}% -> {mask_ratio_end*100:.0f}%")
        else:
            print(f"  Mask ratio: {mask_ratio} ({num_holes} holes)")
        print(f"  Loss weights: recon={recon_weight}, contrastive={contrastive_weight}, freq={freq_weight}, cosine={cosine_weight}")
        print(f"  Loss Norm: {use_loss_norm}" + (f" (momentum={loss_norm_momentum})" if use_loss_norm else ""))
        print(f"  Device: {device}")

    # Build patch-wise masking (like original MAE paper)
    if dim == 1:
        img_size = (cfg.signal_length,)
    else:
        img_size = tuple(cfg.input_size)

    masking = build_mae_masking(
        input_size=img_size,
        patch_size=patch_size_tuple,
        mask_ratio=mask_ratio,
        dim=dim
    )
    if is_main_process(rank):
        print(f"  Masking: {masking.num_masked}/{masking.total_patches} patches ({mask_ratio*100:.0f}%)")

    # Create dummy tokenizer (MAE doesn't use text, but MedicalDataset requires it)
    # DummyTokenizer is defined at module level for pickle/DDP compatibility
    dummy_tokenizer = DummyTokenizer()

    # Disable signal augmentation for MAE (we only use masking, not noise/contrast augmentation)
    original_use_augmentation = cfg.use_augmentation
    cfg.use_augmentation = False

    # Datasets
    if is_main_process(rank):
        print(f"\n[Loading Datasets]")
        print(f"  Signal Augmentation: OFF (MAE uses masking only)")
        print(f"  Mode: MAE pretraining (using all images, text not required)")
    # MAE pretraining: use all images regardless of text availability
    # require_text=False means images without text labels will also be included
    base_train_ds = MedicalDataset(cfg.excel_file, dummy_tokenizer, data_mode=data_mode, split='train', require_text=False)
    base_val_ds = MedicalDataset(cfg.excel_file, dummy_tokenizer, data_mode=data_mode, split='val', require_text=False)

    # Restore original setting
    cfg.use_augmentation = original_use_augmentation

    train_ds = MAEDataset(base_train_ds, masking=masking)
    val_ds = MAEDataset(base_val_ds, masking=masking)

    if is_main_process(rank):
        print(f"  Train: {len(train_ds)} samples")
        print(f"  Val: {len(val_ds)} samples")

    # Debug mode: use subset of data
    if getattr(cfg, 'debug_mode', False):
        debug_fraction = getattr(cfg, 'debug_data_fraction', 0.1)
        train_size = int(len(train_ds) * debug_fraction)
        val_size = int(len(val_ds) * debug_fraction)
        train_ds = torch.utils.data.Subset(train_ds, range(train_size))
        val_ds = torch.utils.data.Subset(val_ds, range(val_size))
        if is_main_process(rank):
            print(f"  [DEBUG] Using {debug_fraction*100:.0f}% of data: Train={train_size}, Val={val_size}")

    # DataLoaders (using utils.py)
    train_loader = create_dataloader(
        train_ds, batch_size=mae_batch_size, shuffle=True,
        num_workers=cfg.num_workers, collate_fn=mae_collate_fn,
        use_ddp=use_ddp, rank=rank, world_size=world_size, drop_last=True
    )
    val_loader = create_dataloader(
        val_ds, batch_size=mae_batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=mae_collate_fn,
        use_ddp=use_ddp, rank=rank, world_size=world_size, drop_last=False
    )

    # Model: build from models.py (supports ViT and Hiera)
    encoder_type = getattr(cfg, 'encoder_type', 'vit')
    if is_main_process(rank):
        print(f"\n[Model: {encoder_type.upper()} AutoEncoder]")
    model, _ = build_signal_encoder(cfg, for_mae=True)
    model = model.to(device)

    # Wrap with DDP if using multiple GPUs
    if use_ddp:
        model = wrap_model_ddp(model, rank, find_unused_parameters=True)

    # Count parameters
    if is_main_process(rank):
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Total parameters: {total_params:,}")
        print(f"  Encoder type: {encoder_type}")
        print(f"  Input: ({cfg.input_channels}, {cfg.signal_length if dim == 1 else cfg.input_size})")
        print(f"  Patch size: {patch_size_tuple} ({num_patches} patches)")

    # Loss functions
    recon_loss_fn = nn.L1Loss()
    contrastive_loss_fn = ContrastiveLoss(temperature=0.05)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=mae_lr, weight_decay=0.05)

    # Learning rate scheduler with warmup
    def lr_lambda(epoch):
        if epoch < mae_warmup_epochs:
            return (epoch + 1) / mae_warmup_epochs
        return 0.5 * (1 + np.cos(np.pi * (epoch - mae_warmup_epochs) / (mae_epochs - mae_warmup_epochs)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Mixed precision
    scaler = torch.amp.GradScaler('cuda') if cfg.use_amp else None

    # Log directory
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    log_dir = os.path.join("logs", config_name)
    os.makedirs(log_dir, exist_ok=True)

    # Training history
    train_losses = {'total': [], 'recon': [], 'contrastive': [], 'freq': [], 'cosine': []}
    val_losses = []
    best_val_loss = float('inf')

    # Initialize Loss Scale Normalizer if enabled (AMP compatible)
    loss_normalizer = None
    if use_loss_norm:
        loss_normalizer = LossScaleNormalizer(
            num_losses=4,  # recon, cont, freq, cos
            momentum=loss_norm_momentum
        )
        if is_main_process(rank):
            print(f"[LossNorm] Enabled with momentum={loss_norm_momentum}")

    # Resume from existing checkpoint if available (weights only, epoch starts from 1)
    checkpoint_path = os.path.join(log_dir, 'mae_best.pt')
    if os.path.exists(checkpoint_path):
        if is_main_process(rank):
            print(f"\n[Resume] Found existing checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Load model weights (handle DDP wrapper)
        model_to_load = get_model_base(model)
        model_to_load.load_state_dict(checkpoint['model_state_dict'])

        # Use previous best_val_loss as reference
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        prev_epoch = checkpoint.get('epoch', 0)

        if is_main_process(rank):
            print(f"  Loaded weights from epoch {prev_epoch} (val_loss={best_val_loss:.4f})")
            print(f"  Training will start from epoch 1 with fresh scheduler")
    else:
        if is_main_process(rank):
            print(f"\n[Resume] No checkpoint found. Training from scratch.")

    if is_main_process(rank):
        print("\n" + "=" * 60)
        print("Starting MAE Pretraining...")
        print("=" * 60)

    for epoch in range(1, mae_epochs + 1):
        model.train()
        epoch_losses = {'total': 0, 'recon': 0, 'contrastive': 0, 'freq': 0, 'cosine': 0}
        num_batches = 0

        # Curriculum Masking: linearly increase mask ratio
        if use_curriculum:
            progress = (epoch - 1) / max(mae_epochs - 1, 1)  # 0 to 1
            current_mask_ratio = mask_ratio_start + progress * (mask_ratio_end - mask_ratio_start)
            new_masking = build_mae_masking(
                input_size=img_size,
                patch_size=patch_size_tuple,
                mask_ratio=current_mask_ratio,
                dim=dim
            )
            train_ds.masking = new_masking
            val_ds.masking = new_masking
            if is_main_process(rank):
                print(f"[Curriculum] Epoch {epoch}: mask_ratio={current_mask_ratio:.2f}")

        # Set epoch for DDP sampler
        if use_ddp and hasattr(train_loader, 'sampler'):
            train_loader.sampler.set_epoch(epoch)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{mae_epochs}", disable=not is_main_process(rank))
        for batch in pbar:
            gt_signal, masked_signal, signal_2, _ = batch  # Ignore signal_paths during training
            gt_signal = gt_signal.to(device)
            masked_signal = masked_signal.to(device)
            signal_2 = signal_2.to(device)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=cfg.use_amp):
                # Forward pass
                recon, hidden_states_1 = model(masked_signal)
                _, hidden_states_2 = model(signal_2)

                # Use last hidden state for contrastive loss
                hidden_1 = hidden_states_1[-1].mean(dim=1)
                hidden_2 = hidden_states_2[-1].mean(dim=1)

                # Losses
                recon_loss = recon_loss_fn(recon, gt_signal)
                cont_loss = contrastive_loss_fn(hidden_1, hidden_2)
                freq_loss = frequency_loss(recon, gt_signal, dim=dim)

                # Cosine similarity loss for semantic consistency
                cos_loss = 1 - F.cosine_similarity(
                    recon.flatten(2), gt_signal.flatten(2), dim=-1
                ).mean()

                # Apply Loss Scale Normalization if enabled (AMP compatible)
                if loss_normalizer is not None:
                    losses = [recon_loss, cont_loss, freq_loss, cos_loss]
                    scale_factors = loss_normalizer.get_scale_factors(losses)

                    # Apply scale factors to base weights
                    total_loss = (recon_weight * scale_factors[0] * recon_loss +
                                 contrastive_weight * scale_factors[1] * cont_loss +
                                 freq_weight * scale_factors[2] * freq_loss +
                                 cosine_weight * scale_factors[3] * cos_loss)
                else:
                    total_loss = (recon_weight * recon_loss +
                                 contrastive_weight * cont_loss +
                                 freq_weight * freq_loss +
                                 cosine_weight * cos_loss)

            # Backward pass
            if scaler is not None:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # Record losses
            epoch_losses['total'] += total_loss.item()
            epoch_losses['recon'] += recon_loss.item()
            epoch_losses['contrastive'] += cont_loss.item()
            epoch_losses['freq'] += freq_loss.item()
            epoch_losses['cosine'] += cos_loss.item()
            num_batches += 1

            pbar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'recon': f"{recon_loss.item():.4f}",
                'lr': f"{scheduler.get_last_lr()[0]:.2e}"
            })

        scheduler.step()

        # Average epoch losses
        for key in epoch_losses:
            train_losses[key].append(epoch_losses[key] / num_batches)

        if is_main_process(rank):
            print(f"Epoch {epoch}: Total={train_losses['total'][-1]:.4f}, "
                  f"Recon={train_losses['recon'][-1]:.4f}, "
                  f"Contrastive={train_losses['contrastive'][-1]:.4f}, "
                  f"Freq={train_losses['freq'][-1]:.4f}")

            # Log Loss Scale Normalization statistics if enabled
            if loss_normalizer is not None:
                ln_stats = loss_normalizer.get_stats()
                print(f"  LossNorm: recon={ln_stats['loss_scale_recon']:.4f}, "
                      f"cont={ln_stats['loss_scale_cont']:.4f}, "
                      f"freq={ln_stats['loss_scale_freq']:.4f}, "
                      f"cos={ln_stats['loss_scale_cos']:.4f}")

        # Validation (only on rank 0)
        if (epoch % mae_val_interval == 0 or epoch == mae_epochs) and is_main_process(rank):
            # Get base model for evaluation (unwrap DDP)
            eval_model = get_model_base(model)
            eval_model.eval()
            val_loss = 0
            val_batches = 0
            best_sample_this_epoch = None  # Track best sample for nifti saving
            best_sample_loss = float('inf')

            with torch.no_grad():
                for batch in val_loader:
                    gt_signal, masked_signal, signal_2, signal_paths = batch
                    gt_signal = gt_signal.to(device)
                    masked_signal = masked_signal.to(device)

                    with torch.amp.autocast('cuda', enabled=cfg.use_amp):
                        recon, _ = eval_model(masked_signal)
                        loss = recon_loss_fn(recon, gt_signal)

                    val_loss += loss.item()
                    val_batches += 1

                    # Track best sample for 3D nifti saving
                    if cfg.data_mode == '3d' and loss.item() < best_sample_loss:
                        best_sample_loss = loss.item()
                        best_sample_this_epoch = (
                            gt_signal[0].clone(),
                            masked_signal[0].clone(),
                            recon[0].clone(),
                            signal_paths[0]
                        )

            val_loss /= val_batches
            val_losses.append(val_loss)
            if use_curriculum:
                print(f"  Validation loss: {val_loss:.4f} (mask_ratio={current_mask_ratio:.2f})")
            else:
                print(f"  Validation loss: {val_loss:.4f}")

            # Save best model (save base model, not DDP wrapper)
            if val_loss < best_val_loss:
                best_val_loss = val_loss

                # Save best validation sample as nii.gz (3D only)
                if cfg.data_mode == '3d' and best_sample_this_epoch is not None:
                    gt, masked, rec, path = best_sample_this_epoch
                    if save_best_val_nifti(gt, masked, rec, path, log_dir):
                        print(f"  Saved best val nifti: {os.path.basename(path)}")

                torch.save({
                    'epoch': epoch,
                    'model_state_dict': eval_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'config': {
                        'encoder_type': encoder_type,
                        'in_channels': cfg.input_channels,
                        'img_size': img_size,
                        'patch_size': patch_size_tuple,
                        'spatial_dims': dim,
                        'hidden_size': cfg.monai_embed_dim,
                        'mlp_dim': cfg.monai_mlp_dim,
                        'num_layers': cfg.monai_num_layers,
                        'num_heads': cfg.monai_num_heads,
                    }
                }, os.path.join(log_dir, 'mae_best.pt'))
                print(f"  Saved best model (val_loss={val_loss:.4f})")

            # Visualize reconstruction
            visualize_reconstruction(eval_model, val_loader, masking, device, log_dir, epoch, dim=dim)

        # Plot losses periodically (only on rank 0)
        if (epoch % 5 == 0 or epoch == mae_epochs) and is_main_process(rank):
            plot_mae_losses(log_dir, train_losses, val_losses, mae_val_interval)

    # Only rank 0 saves final model and prints completion message
    if is_main_process(rank):
        print("\n" + "=" * 60)
        print("MAE Pretraining Complete!")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Models saved to: {log_dir}/")
        print("=" * 60)

        # Extract encoder weights from BEST model for CLIP training
        best_checkpoint = torch.load(os.path.join(log_dir, 'mae_best.pt'), map_location='cpu', weights_only=False)
        best_state_dict = best_checkpoint['model_state_dict']
        # encoder_type was already defined above

        encoder_state_dict = {}
        for name, param in best_state_dict.items():
            if encoder_type == 'hiera':
                # For HieraAutoEnc, extract encoder.* weights
                if name.startswith('encoder.'):
                    new_name = name[8:]  # Remove 'encoder.' prefix
                    encoder_state_dict[new_name] = param
            else:
                # For ViTAutoEnc, keep encoder layers, skip decoder layers
                if name.startswith('patch_embedding') or name.startswith('blocks') or name.startswith('norm'):
                    encoder_state_dict[name] = param

        # Save encoder weights with config info for CLIP training
        torch.save({
            'state_dict': encoder_state_dict,
            'config': {
                'encoder_type': encoder_type,
                'patch_size': patch_size_tuple,
                'embed_dim': cfg.monai_embed_dim,
                'spatial_dims': dim,
            }
        }, os.path.join(log_dir, 'mae_encoder.pt'))
        print(f"Encoder weights ({encoder_type}) saved to: {log_dir}/mae_encoder.pt")
        print(f"  Config: encoder_type={encoder_type}, patch_size={patch_size_tuple}, embed_dim={cfg.monai_embed_dim}")

    # Cleanup DDP
    if use_ddp:
        cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description='MAE Pretraining')
    parser.add_argument('config', type=str, help='Path to config YAML file')
    parser.add_argument('--debug', action='store_true', help='Debug mode: use 10%% of data for quick testing')
    args = parser.parse_args()

    # Detect number of available GPUs
    world_size = torch.cuda.device_count()

    if world_size > 1:
        # Multi-GPU: use DDP
        print(f"\n[DDP Mode] Detected {world_size} GPUs")
        # Load config first to get base settings
        cfg.load_from_yaml(args.config)
        if args.debug:
            cfg.debug_mode = True
            cfg.debug_data_fraction = 0.1
            print("  DEBUG MODE ENABLED - Using 10% of data")
        mp.spawn(
            train,
            args=(world_size, args.config, args.debug),
            nprocs=world_size,
            join=True
        )
    else:
        # Single GPU: no DDP
        if args.debug:
            cfg.debug_mode = True
            cfg.debug_data_fraction = 0.1
            print("\n" + "=" * 60)
            print("  DEBUG MODE ENABLED - Using 10% of data")
            print("=" * 60)
        train(rank=0, world_size=1, config_path=args.config, debug_mode=args.debug)


if __name__ == '__main__':
    main()
