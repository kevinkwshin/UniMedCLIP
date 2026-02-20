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
# DDP
# ============================================================================

def setup_distributed(rank, world_size, port='12355'):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_model_ddp(model, rank, find_unused_parameters=False):
    return DDP(model, device_ids=[rank], find_unused_parameters=find_unused_parameters)


def is_main_process(rank=0):
    return rank == 0


def sync_across_processes(tensor, world_size):
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= world_size
    return tensor


# ============================================================================
# DataLoader
# ============================================================================

def create_dataloader(dataset, batch_size, shuffle=True, num_workers=4,
                      collate_fn=None, use_ddp=False, rank=0, world_size=1,
                      drop_last=False, pin_memory=True):
    if use_ddp:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                          num_workers=num_workers, pin_memory=pin_memory,
                          collate_fn=collate_fn, drop_last=drop_last)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=pin_memory,
                      collate_fn=collate_fn, drop_last=drop_last)


# ============================================================================
# Logger
# ============================================================================

class Logger:
    def __init__(self, log_file, metrics_csv=None, rank=0, fresh_start=False):
        self.log_file = log_file
        self.metrics_csv = metrics_csv
        self.rank = rank
        self.metrics_history = []

        if rank == 0:
            os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else '.', exist_ok=True)
            if fresh_start:
                with open(log_file, 'w') as f:
                    f.write(f"{'='*80}\n")
                    f.write(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"{'='*80}\n\n")
                if metrics_csv and os.path.exists(metrics_csv):
                    os.remove(metrics_csv)

    def log(self, message):
        if self.rank == 0:
            print(message)
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(message + '\n')
                f.flush()

    def log_metrics(self, epoch, metrics_dict):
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
# Utilities
# ============================================================================

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(rank=0):
    if torch.cuda.is_available():
        return torch.device(f'cuda:{rank}')
    return torch.device('cpu')


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_base(model):
    if hasattr(model, 'module'):
        return model.module
    return model


# ============================================================================
# Auto Batch Size
# ============================================================================

def auto_find_batch_size(model, dataset, collate_fn, initial_batch_size,
                         device, rank=0, world_size=1, min_batch_size=1,
                         use_ddp=False, num_workers=0):
    """Find the largest batch size that fits in GPU memory by halving on OOM.

    Strategy: start from `initial_batch_size` (upper bound from YAML), run a
    dummy forward+backward pass, and halve on OOM until success.

    For DDP, only rank 0 runs the search (rank 0 has highest memory overhead).
    The result is broadcast to all ranks.

    Returns the found batch size (int).
    """
    if use_ddp and rank != 0:
        # Wait for rank 0 to find the batch size, then receive it
        result = torch.zeros(1, dtype=torch.long, device=device)
        dist.broadcast(result, src=0)
        return result.item()

    bs = initial_batch_size
    found = False

    while bs >= min_batch_size:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            loader = DataLoader(dataset, batch_size=bs, shuffle=False,
                                num_workers=0, collate_fn=collate_fn,
                                drop_last=True, pin_memory=False)
            batch = next(iter(loader))

            # Run a dummy forward + backward
            model.train()
            with torch.amp.autocast('cuda', enabled=True):
                _dummy_forward_backward(model, batch, device)

            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            found = True
            break
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            if 'out of memory' in str(e).lower() or 'CUDA' in str(e):
                torch.cuda.empty_cache()
                old_bs = bs
                bs = bs // 2
                if rank == 0:
                    print(f"  [AutoBS] OOM at batch_size={old_bs}, trying {bs}")
            else:
                raise

    if not found:
        bs = min_batch_size
        if rank == 0:
            print(f"  [AutoBS] WARNING: fell back to min_batch_size={min_batch_size}")

    if rank == 0:
        print(f"  [AutoBS] Selected batch_size={bs}")

    # Broadcast result to all ranks
    if use_ddp:
        result = torch.tensor([bs], dtype=torch.long, device=device)
        dist.broadcast(result, src=0)

    # Clean up after search
    torch.cuda.empty_cache()
    model.zero_grad(set_to_none=True)
    return bs


def _dummy_forward_backward(model, batch, device):
    """Run a single forward+backward pass for memory estimation.
    Must match the actual training loop exactly.
    Supports both CLIP (3-element batch) and MAE (4-element batch) formats."""
    if len(batch) == 3:
        # CLIP format: (images, texts, emr_tokens)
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
        out = model(images, texts, emr_tokens)
        loss = sum(o.mean() for o in out if isinstance(o, torch.Tensor) and o.requires_grad)
        if isinstance(loss, torch.Tensor) and loss.requires_grad:
            loss.backward()
    elif len(batch) == 4:
        # MAE format: (gt_signal, masked_signal, signal_2, paths)
        # Actual train loop does TWO forward passes: model(masked) + model(signal_2)
        gt_signal, masked_signal, signal_2, _ = batch
        gt_signal = gt_signal.to(device)
        masked_signal = masked_signal.to(device)
        signal_2 = signal_2.to(device)
        recon, hidden_states_1 = model(masked_signal)
        _, hidden_states_2 = model(signal_2)
        loss = torch.nn.functional.l1_loss(recon, gt_signal)
        h1 = hidden_states_1[-1].mean(dim=1)
        h2 = hidden_states_2[-1].mean(dim=1)
        loss = loss + torch.nn.functional.cosine_embedding_loss(
            h1, h2, torch.ones(h1.size(0), device=device))
        loss.backward()
    else:
        raise ValueError(f"Unknown batch format with {len(batch)} elements")
    model.zero_grad(set_to_none=True)
