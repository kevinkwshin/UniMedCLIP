# -*- coding: utf-8 -*-
"""
Common utilities for CLIP and MAE training.

Provides:
- DDP setup/cleanup functions
- DataLoader creation with DDP support
- Logger class
- Seed setting
"""

import os
import csv
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from datetime import datetime


# ============================================================================
# DDP Utilities
# ============================================================================

def setup_distributed(rank, world_size, port='12355'):
    """
    Initialize distributed training.

    Args:
        rank: Process rank (0 to world_size-1)
        world_size: Total number of processes
        port: Master port for communication
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_model_ddp(model, rank, find_unused_parameters=False):
    """
    Wrap model with DistributedDataParallel.

    Args:
        model: PyTorch model
        rank: Process rank
        find_unused_parameters: Whether to find unused parameters (slower but safer)

    Returns:
        DDP-wrapped model
    """
    return DDP(model, device_ids=[rank], find_unused_parameters=find_unused_parameters)


def is_main_process(rank=0):
    """Check if current process is the main process (rank 0)."""
    return rank == 0


def sync_across_processes(tensor, world_size):
    """
    Synchronize tensor across all processes (all-reduce sum).

    Args:
        tensor: Tensor to synchronize
        world_size: Number of processes

    Returns:
        Averaged tensor across all processes
    """
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= world_size
    return tensor


# ============================================================================
# DataLoader Utilities
# ============================================================================

def create_dataloader(dataset, batch_size, shuffle=True, num_workers=4,
                      collate_fn=None, use_ddp=False, rank=0, world_size=1,
                      drop_last=False, pin_memory=True):
    """
    Create DataLoader with optional DDP support.

    Args:
        dataset: PyTorch Dataset
        batch_size: Batch size (per GPU when using DDP)
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        collate_fn: Custom collate function
        use_ddp: Whether to use DistributedDataParallel
        rank: Process rank (for DDP)
        world_size: Total number of processes (for DDP)
        drop_last: Whether to drop last incomplete batch
        pin_memory: Whether to pin memory for faster GPU transfer

    Returns:
        DataLoader instance
    """
    if use_ddp:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            drop_last=drop_last
        )
    else:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            drop_last=drop_last
        )


# ============================================================================
# Logger
# ============================================================================

class Logger:
    """
    Logger that writes to console, file, and optionally CSV.

    Only rank 0 process writes output in DDP mode.
    """

    def __init__(self, log_file, metrics_csv=None, rank=0):
        """
        Initialize logger.

        Args:
            log_file: Path to log file
            metrics_csv: Path to metrics CSV file (optional)
            rank: Process rank (only rank 0 writes)
        """
        self.log_file = log_file
        self.metrics_csv = metrics_csv
        self.rank = rank
        self.metrics_history = []

        # Ensure directory exists
        if rank == 0:
            os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else '.', exist_ok=True)

    def log(self, message):
        """Log message to console and file."""
        if self.rank == 0:
            print(message)
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(message + '\n')
                f.flush()

    def log_metrics(self, epoch, metrics_dict):
        """
        Log metrics and save to CSV.

        Args:
            epoch: Current epoch number
            metrics_dict: Dictionary of metric names and values
        """
        if self.rank == 0:
            metrics_dict['epoch'] = epoch
            metrics_dict['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            self.metrics_history.append(metrics_dict.copy())

            if self.metrics_csv:
                file_exists = os.path.exists(self.metrics_csv)
                with open(self.metrics_csv, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=metrics_dict.keys())
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(metrics_dict)


# ============================================================================
# Seed
# ============================================================================

def set_seed(seed=42):
    """
    Set seed for reproducibility.

    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may slow down training)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


# ============================================================================
# Training Utilities
# ============================================================================

def get_device(rank=0):
    """
    Get device for current process.

    Args:
        rank: Process rank

    Returns:
        torch.device
    """
    if torch.cuda.is_available():
        return torch.device(f'cuda:{rank}')
    return torch.device('cpu')


def count_parameters(model):
    """
    Count trainable parameters in model.

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_base(model):
    """
    Get base model from DDP wrapper.

    Args:
        model: Model (possibly DDP-wrapped)

    Returns:
        Base model without DDP wrapper
    """
    if hasattr(model, 'module'):
        return model.module
    return model
