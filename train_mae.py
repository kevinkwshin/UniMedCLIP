import os
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'

from monai.losses import ContrastiveLoss

from config import cfg
from data import MedicalDataset, MAEDataset, mae_collate_fn, DummyTokenizer
from models import build_signal_encoder, build_mae_masking
from utils import (
    setup_distributed, cleanup_distributed, wrap_model_ddp,
    create_dataloader, set_seed, get_device, get_model_base,
    Logger, is_main_process, auto_find_batch_size,
)


# ============================================================================
# 3D NIfTI Saving
# ============================================================================

def save_best_val_nifti(gt_signal, masked_signal, recon, signal_path, log_dir):
    """Save validation NIfTI files. Supports single-channel (C,D,H,W) with C=1
    and multi-channel (C,D,H,W) with C>1 (e.g. multi-window HU)."""
    try:
        orig_nii = nib.load(signal_path)
        affine = orig_nii.affine
        orig_shape = orig_nii.shape

        gt_np = gt_signal.cpu().numpy()      # (C, D, H, W)
        masked_np = masked_signal.cpu().numpy()
        recon_np = recon.cpu().numpy()

        # Ensure 4D: (C, D, H, W)
        if gt_np.ndim == 3:
            gt_np = gt_np[np.newaxis]
            masked_np = masked_np[np.newaxis]
            recon_np = recon_np[np.newaxis]

        num_channels = gt_np.shape[0]

        def resize_to_original(arr_3d, target_shape):
            """Resize a single 3D volume (D,H,W) back to original NIfTI shape."""
            target_dhw = (target_shape[2], target_shape[0], target_shape[1])
            arr_tensor = torch.from_numpy(arr_3d).float().unsqueeze(0).unsqueeze(0)
            resized = F.interpolate(arr_tensor, size=target_dhw, mode='trilinear', align_corners=False)
            resized_np = resized.squeeze().numpy()
            return resized_np.transpose(1, 2, 0)

        out_dir = os.path.join(log_dir, 'best_val_samples')
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.basename(signal_path).replace('.nii.gz', '').replace('.nii', '')

        for ch in range(num_channels):
            suffix = f'_w{ch}' if num_channels > 1 else ''
            gt_nifti = resize_to_original(gt_np[ch], orig_shape)
            masked_nifti = resize_to_original(masked_np[ch], orig_shape)
            recon_nifti = resize_to_original(recon_np[ch], orig_shape)

            nib.save(nib.Nifti1Image(gt_nifti.astype(np.float32), affine),
                     os.path.join(out_dir, f'{base}{suffix}_original.nii.gz'))
            nib.save(nib.Nifti1Image(masked_nifti.astype(np.float32), affine),
                     os.path.join(out_dir, f'{base}{suffix}_masked.nii.gz'))
            nib.save(nib.Nifti1Image(recon_nifti.astype(np.float32), affine),
                     os.path.join(out_dir, f'{base}{suffix}_reconstructed.nii.gz'))
        return True
    except Exception as e:
        print(f"  Warning: Failed to save nifti: {e}")
        return False


# ============================================================================
# Loss Functions
# ============================================================================

def frequency_loss(pred, target, dim=1):
    with torch.amp.autocast('cuda', enabled=False):
        pred_fp32 = pred.float()
        target_fp32 = target.float()
        if dim == 1:
            pred_fft = torch.fft.rfft(pred_fp32, dim=-1)
            target_fft = torch.fft.rfft(target_fp32, dim=-1)
        elif dim == 2:
            pred_fft = torch.fft.rfft2(pred_fp32)
            target_fft = torch.fft.rfft2(target_fp32)
        elif dim == 3:
            pred_fft = torch.fft.rfftn(pred_fp32, dim=(-3, -2, -1))
            target_fft = torch.fft.rfftn(target_fp32, dim=(-3, -2, -1))
        else:
            return torch.tensor(0.0, device=pred.device)
        return nn.functional.l1_loss(torch.abs(pred_fft), torch.abs(target_fft))


class LossScaleNormalizer:
    def __init__(self, num_losses, momentum=0.99, eps=1e-8):
        self.num_losses = num_losses
        self.momentum = momentum
        self.eps = eps
        self.running_means = [1.0] * num_losses
        self.initialized = False

    def get_scale_factors(self, losses):
        loss_vals = []
        for loss in losses:
            val = loss.detach().item() if loss.requires_grad else 0.0
            loss_vals.append(max(val, self.eps))
        if not self.initialized:
            self.running_means = loss_vals.copy()
            self.initialized = True
        else:
            for i in range(self.num_losses):
                self.running_means[i] = (self.momentum * self.running_means[i] +
                                         (1 - self.momentum) * loss_vals[i])
        avg_mean = sum(self.running_means) / self.num_losses
        return [avg_mean / (m + self.eps) for m in self.running_means]

    def get_stats(self):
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
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    epochs = range(1, len(train_losses['total']) + 1)
    val_epochs = [i * val_interval for i in range(1, len(val_losses) + 1)]

    axes[0].plot(epochs, train_losses['total'], 'b-', label='Train', linewidth=2)
    axes[0].plot(val_epochs, val_losses, 'r-o', label='Val', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_losses['recon'], 'g-', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_title('Reconstruction Loss')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, train_losses['contrastive'], 'm-', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_title('Contrastive Loss')
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(epochs, train_losses['freq'], 'c-', linewidth=2)
    axes[3].set_xlabel('Epoch')
    axes[3].set_title('Frequency Loss')
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'mae_training_curves.png'), dpi=150)
    plt.close()


def visualize_reconstruction_from_samples(gt_tensor, masked_tensor, recon_tensor,
                                           log_dir, epoch, dim=1, suffix='best'):
    """Plot reconstruction results from pre-collected tensors (no data loading needed).
    gt_tensor, masked_tensor, recon_tensor: (N, C, ...) on CPU.
    """
    gt_signal = gt_tensor
    masked = masked_tensor
    recon = recon_tensor
    num_samples = gt_signal.shape[0]
    num_channels = gt_signal.shape[1]

    # For 3D multi-channel: rows = channels × samples, cols = Original/Masked/Reconstructed
    if dim == 3 and num_channels > 1:
        n_rows = num_channels * num_samples
        fig, axes = plt.subplots(n_rows, 3, figsize=(12, 3 * n_rows))
        if n_rows == 1:
            axes = axes[np.newaxis, :]

        mid_slice = gt_signal.shape[2] // 2
        for i in range(num_samples):
            for ch in range(num_channels):
                row = i * num_channels + ch
                gt_vis = gt_signal[i, ch, mid_slice].numpy()
                masked_vis = masked[i, ch, mid_slice].numpy()
                recon_vis = recon[i, ch, mid_slice].numpy()

                axes[row, 0].imshow(gt_vis, cmap='gray')
                axes[row, 1].imshow(masked_vis, cmap='gray')
                axes[row, 2].imshow(recon_vis, cmap='gray')
                axes[row, 0].set_ylabel(f'S{i} W{ch}', fontsize=10)
                for c in range(3):
                    axes[row, c].axis('off')
                if row == 0:
                    axes[0, 0].set_title('Original')
                    axes[0, 1].set_title('Masked')
                    axes[0, 2].set_title('Reconstructed')

    else:
        if dim == 2:
            fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
        else:
            fig, axes = plt.subplots(num_samples, 3, figsize=(15, 3 * num_samples))
        if num_samples == 1:
            axes = axes[np.newaxis, :]

        for i in range(num_samples):
            if dim == 1:
                gt_vis = gt_signal[i, 0].numpy()
                masked_vis = masked[i, 0].numpy()
                recon_vis = recon[i, 0].numpy()
            elif dim == 2:
                if num_channels == 3:
                    gt_vis = np.clip(gt_signal[i].permute(1, 2, 0).numpy(), 0, 1)
                    masked_vis = np.clip(masked[i].permute(1, 2, 0).numpy(), 0, 1)
                    recon_vis = np.clip(recon[i].permute(1, 2, 0).numpy(), 0, 1)
                    gt_vis = np.transpose(gt_vis, (1, 0, 2))
                    masked_vis = np.transpose(masked_vis, (1, 0, 2))
                    recon_vis = np.transpose(recon_vis, (1, 0, 2))
                else:
                    gt_vis = np.rot90(gt_signal[i, 0].numpy(), k=1)
                    masked_vis = np.rot90(masked[i, 0].numpy(), k=1)
                    recon_vis = np.rot90(recon[i, 0].numpy(), k=1)
            else:  # dim == 3, single channel
                mid_slice = gt_signal.shape[2] // 2
                gt_vis = gt_signal[i, 0, mid_slice].numpy()
                masked_vis = masked[i, 0, mid_slice].numpy()
                recon_vis = recon[i, 0, mid_slice].numpy()

            cmap = None if (dim == 2 and gt_vis.ndim == 3) else 'gray'

            if dim == 1:
                axes[i, 0].plot(gt_vis)
                axes[i, 1].plot(masked_vis)
                axes[i, 2].plot(recon_vis)
            else:
                axes[i, 0].imshow(gt_vis, cmap=cmap)
                axes[i, 1].imshow(masked_vis, cmap=cmap)
                axes[i, 2].imshow(recon_vis, cmap=cmap)
            axes[i, 0].set_title('Original' if i == 0 else '')
            axes[i, 1].set_title('Masked' if i == 0 else '')
            axes[i, 2].set_title('Reconstructed' if i == 0 else '')
            axes[i, 0].axis('off' if dim != 1 else 'on')
            axes[i, 1].axis('off' if dim != 1 else 'on')
            axes[i, 2].axis('off' if dim != 1 else 'on')

    tag = 'Best' if suffix == 'best' else 'Latest'
    fig.suptitle(f'MAE Reconstruction ({tag} @ Epoch {epoch})', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, f'mae_reconstruction_{suffix}.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# Training
# ============================================================================

def train(rank=0, world_size=1, config_dict_or_path=None, debug_mode=False):
    use_ddp = world_size > 1

    if use_ddp:
        if config_dict_or_path is None:
            raise ValueError("config_dict is required for DDP training")
        cfg.load_from_dict(config_dict_or_path)
        setup_distributed(rank, world_size)
    elif config_dict_or_path is not None:
        cfg.load_from_yaml(config_dict_or_path)

    if debug_mode:
        cfg.debug_mode = True
        cfg.debug_data_fraction = 0.1

    device = get_device(rank)
    set_seed(cfg.seed + rank)

    data_mode = cfg.data_mode
    dim = {'1d': 1, '2d': 2, '3d': 3}[data_mode]
    patch_size_tuple = cfg.get_patch_size(dim)

    if dim == 1:
        img_size = (cfg.signal_length,)
    else:
        img_size = tuple(cfg.input_size)

    num_patches = 1
    for i in range(dim):
        num_patches *= (img_size[i] // patch_size_tuple[i])

    mae_epochs = getattr(cfg, 'mae_epochs', 100)
    mae_batch_size = getattr(cfg, 'mae_batch_size', 8)
    mae_lr = getattr(cfg, 'mae_lr', 1e-4)
    mae_warmup_epochs = getattr(cfg, 'mae_warmup_epochs', 5)
    mae_val_interval = getattr(cfg, 'mae_val_interval', 5)

    recon_weight = getattr(cfg, 'mae_recon_weight', 1.0)
    contrastive_weight = getattr(cfg, 'mae_contrastive_weight', 0.1)
    freq_weight = getattr(cfg, 'mae_freq_weight', 0.1)
    cosine_weight = getattr(cfg, 'mae_cosine_weight', 0.1)

    use_loss_norm = getattr(cfg, 'mae_use_loss_norm', False)
    loss_norm_momentum = getattr(cfg, 'mae_loss_norm_momentum', 0.99)

    use_curriculum = getattr(cfg, 'mae_curriculum_masking', False)
    mask_ratio_start = getattr(cfg, 'mae_mask_ratio_start', 0.5)
    mask_ratio_end = getattr(cfg, 'mae_mask_ratio_end', 0.75)

    mask_ratio = getattr(cfg, 'mae_mask_ratio', 0.5)
    if use_curriculum:
        mask_ratio = mask_ratio_start

    log_dir = cfg.output_dir
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, 'mae_training_log.txt')
    logger = Logger(log_path, rank=rank, fresh_start=True)

    if is_main_process(rank):
        logger.log(f"\n{'='*60}")
        logger.log(f"MAE Pretraining | {world_size} GPU(s)" + (" DDP" if use_ddp else ""))
        logger.log(f"{'='*60}")
        logger.log(f"  Epochs: {mae_epochs}, Batch: {mae_batch_size}, LR: {mae_lr}")
        logger.log(f"  Mode: {data_mode}, Patch: {patch_size_tuple} ({num_patches} patches)")
        mask_info = f"Curriculum {mask_ratio_start*100:.0f}%→{mask_ratio_end*100:.0f}%" if use_curriculum else f"Mask: {mask_ratio}"
        logger.log(f"  {mask_info}")
        logger.log(f"  Weights: recon={recon_weight}, cont={contrastive_weight}, freq={freq_weight}, cos={cosine_weight}")

    masking = build_mae_masking(input_size=img_size, patch_size=patch_size_tuple, mask_ratio=mask_ratio, dim=dim)

    dummy_tokenizer = DummyTokenizer()

    original_use_augmentation = cfg.use_augmentation
    cfg.use_augmentation = False
    base_train_ds = MedicalDataset(cfg.excel_file, dummy_tokenizer, data_mode=data_mode, split='train', require_text=False)
    base_val_ds = MedicalDataset(cfg.excel_file, dummy_tokenizer, data_mode=data_mode, split='val', require_text=False)
    cfg.use_augmentation = original_use_augmentation

    mae_train_ds = MAEDataset(base_train_ds, masking=masking)
    mae_val_ds = MAEDataset(base_val_ds, masking=masking)

    # Keep references to the underlying MAEDataset for curriculum masking updates
    train_ds = mae_train_ds
    val_ds = mae_val_ds

    if is_main_process(rank):
        logger.log(f"  Train: {len(train_ds)}, Val: {len(val_ds)}")

    if getattr(cfg, 'debug_mode', False):
        debug_fraction = getattr(cfg, 'debug_data_fraction', 0.1)
        train_size = int(len(train_ds) * debug_fraction)
        val_size = int(len(val_ds) * debug_fraction)
        train_ds = torch.utils.data.Subset(mae_train_ds, range(train_size))
        val_ds = torch.utils.data.Subset(mae_val_ds, range(val_size))
        if is_main_process(rank):
            logger.log(f"  [DEBUG] Train={train_size}, Val={val_size}")

    encoder_type = getattr(cfg, 'encoder_type', 'vit')
    model, _ = build_signal_encoder(cfg, for_mae=True)
    model = model.to(device)

    if is_main_process(rank):
        total_params = sum(p.numel() for p in model.parameters())
        logger.log(f"  Encoder: {encoder_type.upper()}, Params: {total_params:,}")

    # Auto batch size
    if str(mae_batch_size).lower() == 'auto' or getattr(cfg, 'auto_batch_size', False):
        initial_bs = mae_batch_size if isinstance(mae_batch_size, int) else 32
        if is_main_process(rank):
            logger.log(f"  [AutoBS] Searching from initial={initial_bs}...")
        mae_batch_size = auto_find_batch_size(
            model, train_ds, mae_collate_fn, initial_bs, device,
            rank=rank, world_size=world_size, use_ddp=use_ddp)
        if is_main_process(rank):
            logger.log(f"  [AutoBS] Using batch_size={mae_batch_size}")
    else:
        mae_batch_size = int(mae_batch_size)

    def _make_loaders(bs):
        tl = create_dataloader(
            train_ds, batch_size=bs, shuffle=True,
            num_workers=cfg.num_workers, collate_fn=mae_collate_fn,
            use_ddp=use_ddp, rank=rank, world_size=world_size, drop_last=True)
        vl = create_dataloader(
            val_ds, batch_size=bs, shuffle=False,
            num_workers=cfg.num_workers, collate_fn=mae_collate_fn,
            use_ddp=use_ddp, rank=rank, world_size=world_size, drop_last=False)
        return tl, vl

    train_loader, val_loader = _make_loaders(mae_batch_size)

    if use_ddp:
        model = wrap_model_ddp(model, rank, find_unused_parameters=False)

    recon_loss_fn = nn.L1Loss()
    contrastive_loss_fn = ContrastiveLoss(temperature=0.05)

    optimizer = torch.optim.AdamW(model.parameters(), lr=mae_lr, weight_decay=0.05)

    def lr_lambda(epoch):
        if epoch < mae_warmup_epochs:
            return (epoch + 1) / mae_warmup_epochs
        return 0.5 * (1 + np.cos(np.pi * (epoch - mae_warmup_epochs) / (mae_epochs - mae_warmup_epochs)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda') if cfg.use_amp else None

    train_losses = {'total': [], 'recon': [], 'contrastive': [], 'freq': [], 'cosine': []}
    val_losses = []
    best_val_loss = float('inf')

    loss_normalizer = None
    if use_loss_norm:
        loss_normalizer = LossScaleNormalizer(num_losses=4, momentum=loss_norm_momentum)

    checkpoint_path_resume = os.path.join(log_dir, 'mae_best.pt')
    if os.path.exists(checkpoint_path_resume):
        if is_main_process(rank):
            logger.log(f"  [Resume] Loading {checkpoint_path_resume}")
        checkpoint = torch.load(checkpoint_path_resume, map_location=device, weights_only=False)
        model_to_load = get_model_base(model)
        model_to_load.load_state_dict(checkpoint['model_state_dict'])
        prev_loss = checkpoint.get('val_loss', None)
        if is_main_process(rank):
            logger.log(f"  Loaded weights (prev_loss={prev_loss:.4f}, best_loss reset to inf)")

    # Synchronize all ranks after checkpoint loading
    if use_ddp:
        torch.distributed.barrier()

    if is_main_process(rank):
        logger.log(f"{'='*60}\n")

    for epoch in range(1, mae_epochs + 1):
        model.train()
        epoch_losses = {'total': 0, 'recon': 0, 'contrastive': 0, 'freq': 0, 'cosine': 0}
        num_batches = 0

        if use_curriculum:
            progress = (epoch - 1) / max(mae_epochs - 1, 1)
            current_mask_ratio = mask_ratio_start + progress * (mask_ratio_end - mask_ratio_start)
            new_masking = build_mae_masking(input_size=img_size, patch_size=patch_size_tuple,
                                           mask_ratio=current_mask_ratio, dim=dim)
            mae_train_ds.masking = new_masking
            mae_val_ds.masking = new_masking
            if is_main_process(rank):
                logger.log(f"  [Curriculum] mask_ratio={current_mask_ratio:.2f}")

        if use_ddp and hasattr(train_loader, 'sampler'):
            train_loader.sampler.set_epoch(epoch)

        try:
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{mae_epochs}", disable=not is_main_process(rank))
            for batch in pbar:
                gt_signal, masked_signal, signal_2, _ = batch
                gt_signal = gt_signal.to(device)
                masked_signal = masked_signal.to(device)
                signal_2 = signal_2.to(device)

                optimizer.zero_grad()

                with torch.amp.autocast('cuda', enabled=cfg.use_amp):
                    recon, hidden_states_1 = model(masked_signal)
                    _, hidden_states_2 = model(signal_2)

                    hidden_1 = hidden_states_1[-1].mean(dim=1)
                    hidden_2 = hidden_states_2[-1].mean(dim=1)

                    recon_loss = recon_loss_fn(recon, gt_signal)
                    cont_loss = contrastive_loss_fn(hidden_1, hidden_2)
                    freq_loss_val = frequency_loss(recon, gt_signal, dim=dim)
                    cos_loss = 1 - F.cosine_similarity(recon.flatten(2), gt_signal.flatten(2), dim=-1).mean()

                    if loss_normalizer is not None:
                        losses = [recon_loss, cont_loss, freq_loss_val, cos_loss]
                        scale_factors = loss_normalizer.get_scale_factors(losses)
                        total_loss = (recon_weight * scale_factors[0] * recon_loss +
                                     contrastive_weight * scale_factors[1] * cont_loss +
                                     freq_weight * scale_factors[2] * freq_loss_val +
                                     cosine_weight * scale_factors[3] * cos_loss)
                    else:
                        total_loss = (recon_weight * recon_loss +
                                     contrastive_weight * cont_loss +
                                     freq_weight * freq_loss_val +
                                     cosine_weight * cos_loss)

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

                epoch_losses['total'] += total_loss.item()
                epoch_losses['recon'] += recon_loss.item()
                epoch_losses['contrastive'] += cont_loss.item()
                epoch_losses['freq'] += freq_loss_val.item()
                epoch_losses['cosine'] += cos_loss.item()
                num_batches += 1

                pbar.set_postfix({
                    'loss': f"{total_loss.item():.4f}",
                    'recon': f"{recon_loss.item():.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.2e}"
                })
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            if 'out of memory' in str(e).lower():
                torch.cuda.empty_cache()
                model.zero_grad(set_to_none=True)
                mae_batch_size = mae_batch_size // 2
                if mae_batch_size < 1:
                    raise RuntimeError("Batch size reduced to 0, cannot continue")
                if is_main_process(rank):
                    logger.log(f"  [OOM] Reducing batch_size to {mae_batch_size}, restarting epoch {epoch}")
                train_loader, val_loader = _make_loaders(mae_batch_size)
                continue
            raise

        scheduler.step()

        for key in epoch_losses:
            train_losses[key].append(epoch_losses[key] / num_batches)

        if is_main_process(rank):
            logger.log(f"[Ep {epoch}/{mae_epochs}] loss={train_losses['total'][-1]:.4f} "
                       f"recon={train_losses['recon'][-1]:.4f} "
                       f"cont={train_losses['contrastive'][-1]:.4f} "
                       f"freq={train_losses['freq'][-1]:.4f}")

        # --- Validation: ALL ranks run the forward pass to stay synchronized ---
        do_val = (epoch % mae_val_interval == 0 or epoch == mae_epochs)
        if do_val:
            eval_model = get_model_base(model)
            eval_model.eval()
            val_loss = 0
            val_batches = 0
            best_sample_this_epoch = None
            best_sample_loss = float('inf')
            viz_samples_gt = []   # collect samples for visualization
            viz_samples_masked = []
            viz_samples_recon = []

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

                    if cfg.data_mode == '3d' and loss.item() < best_sample_loss:
                        best_sample_loss = loss.item()
                        best_sample_this_epoch = (
                            gt_signal[0].clone(), masked_signal[0].clone(),
                            recon[0].clone(), signal_paths[0])

                    # Collect first few samples for visualization (rank 0 only uses these)
                    if len(viz_samples_gt) < 4:
                        viz_samples_gt.append(gt_signal[0].cpu().clone())
                        viz_samples_masked.append(masked_signal[0].cpu().clone())
                        viz_samples_recon.append(recon[0].cpu().clone())

            val_loss /= val_batches

            # --- Only rank 0 does saving/logging/visualization ---
            if is_main_process(rank):
                val_losses.append(val_loss)
                logger.log(f"  val_loss={val_loss:.4f}" + (f" ★ best" if val_loss < best_val_loss else f" (best={best_val_loss:.4f})"))

                if val_loss < best_val_loss:
                    best_val_loss = val_loss

                    if cfg.data_mode == '3d' and best_sample_this_epoch is not None:
                        gt, masked, rec, path = best_sample_this_epoch
                        save_best_val_nifti(gt, masked, rec, path, log_dir)

                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': eval_model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': val_loss,
                        'config': {
                            'encoder_type': encoder_type,
                            'in_channels': cfg.model_input_channels,
                            'img_size': img_size,
                            'patch_size': patch_size_tuple,
                            'spatial_dims': dim,
                            'hidden_size': cfg.monai_embed_dim,
                            'mlp_dim': cfg.monai_mlp_dim,
                            'num_layers': cfg.monai_num_layers,
                            'num_heads': cfg.monai_num_heads,
                        }
                    }, os.path.join(log_dir, 'mae_best.pt'))

                    # Visualization using pre-collected samples (no extra data loading)
                    if viz_samples_gt:
                        viz_gt = torch.stack(viz_samples_gt, dim=0)
                        viz_masked = torch.stack(viz_samples_masked, dim=0)
                        viz_recon = torch.stack(viz_samples_recon, dim=0)
                        visualize_reconstruction_from_samples(
                            viz_gt, viz_masked, viz_recon, log_dir, epoch, dim=dim, suffix='best')

                # Always save latest visualization
                if viz_samples_gt:
                    viz_gt = torch.stack(viz_samples_gt, dim=0)
                    viz_masked = torch.stack(viz_samples_masked, dim=0)
                    viz_recon = torch.stack(viz_samples_recon, dim=0)
                    visualize_reconstruction_from_samples(
                        viz_gt, viz_masked, viz_recon, log_dir, epoch, dim=dim, suffix='latest')

        if (epoch % 5 == 0 or epoch == mae_epochs) and is_main_process(rank):
            plot_mae_losses(log_dir, train_losses, val_losses, mae_val_interval)

        # Synchronize all ranks after validation/saving (prevents DDP timeout)
        if use_ddp:
            torch.distributed.barrier()

    if is_main_process(rank):
        logger.log(f"\n{'='*60}")
        logger.log(f"MAE Complete | Best val_loss={best_val_loss:.4f}")
        logger.log(f"{'='*60}")

        best_checkpoint = torch.load(os.path.join(log_dir, 'mae_best.pt'), map_location='cpu', weights_only=False)
        best_state_dict = best_checkpoint['model_state_dict']

        encoder_state_dict = {}
        for name, param in best_state_dict.items():
            if encoder_type == 'hiera':
                if name.startswith('encoder.'):
                    encoder_state_dict[name[8:]] = param
            else:
                if name.startswith('patch_embedding') or name.startswith('blocks') or name.startswith('norm'):
                    encoder_state_dict[name] = param

        torch.save({
            'state_dict': encoder_state_dict,
            'config': {
                'encoder_type': encoder_type,
                'patch_size': patch_size_tuple,
                'embed_dim': cfg.monai_embed_dim,
                'spatial_dims': dim,
            }
        }, os.path.join(log_dir, 'mae_encoder.pt'))
        logger.log(f"Encoder saved: {log_dir}/mae_encoder.pt")

    if use_ddp:
        cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description='MAE Pretraining')
    parser.add_argument('config', type=str, help='Path to config YAML file')
    parser.add_argument('--debug', action='store_true', help='Debug mode: use 10%% of data')
    args = parser.parse_args()

    world_size = torch.cuda.device_count()

    if world_size > 1:
        print(f"\n[DDP Mode] Detected {world_size} GPUs")
        cfg.load_from_yaml(args.config)
        if args.debug:
            cfg.debug_mode = True
            cfg.debug_data_fraction = 0.1
        config_dict = cfg.to_dict()
        mp.spawn(train, args=(world_size, config_dict, args.debug), nprocs=world_size, join=True)
    else:
        if args.debug:
            print("\n" + "=" * 60)
            print("  DEBUG MODE ENABLED - Using 10% of data")
            print("=" * 60)
        train(rank=0, world_size=1, config_dict_or_path=args.config, debug_mode=args.debug)


if __name__ == '__main__':
    main()
