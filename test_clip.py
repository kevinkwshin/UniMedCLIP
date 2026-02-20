"""
CLIP Evaluation — zero-shot, linear probing, retrieval.

Usage:
    # Full evaluation on test set (retrieval + zero-shot + linear probe)
    python test_clip.py config/ECGFM_SIGLIP_customViT.yaml

    # Single mode
    python test_clip.py config/ECGFM_SIGLIP_customViT.yaml --mode zeroshot
    python test_clip.py config/ECGFM_SIGLIP_customViT.yaml --mode linear_probe
    python test_clip.py config/ECGFM_SIGLIP_customViT.yaml --mode retrieval

    # Single file zero-shot
    python test_clip.py config/ECGFM_SIGLIP_customViT.yaml --input ecg.npy --positive "Arrhythmia"
"""
import sys, os, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import cfg
from data import (
    MedicalDataset, collate_fn, load_image_universal,
    preprocess_1d_signal, preprocess_2d_image, preprocess_3d_volume,
)
from train_clip import (
    CLIPModel, ClipLoss, SigLipLoss,
    compute_retrieval_metrics, compute_similarity_stats, compute_feature_stats,
    save_tsne_visualization,
)
from utils import Logger, set_seed


# ============================================================================
# Helpers
# ============================================================================

def load_model(checkpoint_path, device):
    model = CLIPModel()
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.to(device).eval()
    return model


def find_checkpoint(args):
    if args.checkpoint:
        return args.checkpoint
    path = os.path.join(cfg.output_dir, "clip_best.pt")
    if not os.path.exists(path):
        print(f"ERROR: Checkpoint not found: {path}")
        sys.exit(1)
    return path


def preprocess_signal(path):
    img = load_image_universal(path)
    if cfg.data_mode == '3d':
        img = preprocess_3d_volume(img)
        return torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)
    elif cfg.data_mode == '2d':
        return preprocess_2d_image(img).unsqueeze(0)
    elif cfg.data_mode == '1d':
        return preprocess_1d_signal(img).unsqueeze(0)
    raise ValueError(f"Unknown data_mode: {cfg.data_mode}")


@torch.no_grad()
def extract_features(model, loader, device):
    all_signal, all_text = [], []
    for batch in tqdm(loader, desc="Extracting features"):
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
            sig_f, txt_f, _, _ = model(images, texts, emr_tokens)
        all_signal.append(sig_f.cpu())
        all_text.append(txt_f.cpu())
    return torch.cat(all_signal), torch.cat(all_text)


@torch.no_grad()
def extract_signal_features_only(model, loader, device):
    """Extract signal features from a dataset that may not have text (require_text=False)."""
    all_feats = []
    for batch in tqdm(loader, desc="Extracting signal features"):
        images = batch[0].to(device)
        with torch.amp.autocast('cuda', enabled=cfg.use_amp):
            feats = model.encode_signal(images)
        all_feats.append(feats.cpu())
    return torch.cat(all_feats)


def get_labels(dataset, label2idx=None):
    """Get class labels as integer tensor + label names (Unknown 제외).

    Args:
        dataset: MedicalDataset instance
        label2idx: optional pre-built mapping (for consistent indexing across splits)
    Returns:
        labels: integer tensor of valid samples
        label_names: sorted list of class names
        valid_idx: list of original indices (for feature filtering)
    """
    raw = dataset.get_class_labels()
    if raw is None:
        return None, None, None
    # Unknown 제외
    valid_idx = [i for i, l in enumerate(raw) if l != "Unknown"]
    valid_raw = [raw[i] for i in valid_idx]
    if not valid_raw:
        return None, None, None
    if label2idx is None:
        unique = sorted(set(valid_raw))
        label2idx = {l: i for i, l in enumerate(unique)}
    else:
        unique = sorted(label2idx.keys())
    labels = torch.tensor([label2idx[l] for l in valid_raw])
    return labels, unique, valid_idx


def classification_metrics(y_true, y_pred, y_prob, label_names, logger):
    """Compute and log classification metrics."""
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        roc_auc_score, confusion_matrix, classification_report,
    )

    n_classes = len(label_names)
    acc = accuracy_score(y_true, y_pred)
    logger.log(f"  Accuracy: {acc*100:.2f}%")

    avg = 'binary' if n_classes == 2 else 'macro'
    f1 = f1_score(y_true, y_pred, average=avg, zero_division=0)
    prec = precision_score(y_true, y_pred, average=avg, zero_division=0)
    rec = recall_score(y_true, y_pred, average=avg, zero_division=0)
    logger.log(f"  F1: {f1*100:.2f}%  Precision: {prec*100:.2f}%  Recall: {rec*100:.2f}%")

    try:
        if n_classes == 2:
            auc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
        logger.log(f"  AUROC: {auc*100:.2f}%")
    except ValueError:
        auc = None
        logger.log(f"  AUROC: N/A (single class in batch)")

    if n_classes <= 20:
        logger.log(f"\n  Per-class report:")
        report = classification_report(y_true, y_pred, target_names=label_names, zero_division=0)
        for line in report.split('\n'):
            logger.log(f"    {line}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(6, n_classes), max(5, n_classes - 1)))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(label_names, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(label_names, fontsize=8)
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=8)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()

    return {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec, 'auroc': auc}


# ============================================================================
# Evaluation Modes
# ============================================================================

def eval_retrieval(model, device, logger):
    logger.log(f"\n{'='*70}")
    logger.log(f"RETRIEVAL EVALUATION")
    logger.log(f"{'='*70}")

    tokenizer = model.tokenizer
    test_ds = MedicalDataset(cfg.excel_file, tokenizer, data_mode=cfg.data_mode, split='test')
    logger.log(f"  Test samples: {len(test_ds)}")

    loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_fn)

    sig_feats, txt_feats = extract_features(model, loader, device)

    # Loss
    criterion = SigLipLoss() if cfg.loss_type == 'siglip' else ClipLoss()
    logit_scale = model.logit_scale.exp()
    logit_bias = model.logit_bias * 1.0 if model.logit_bias is not None else None
    with torch.no_grad():
        loss = criterion(sig_feats, txt_feats, logit_scale.cpu(), logit_bias.cpu() if logit_bias is not None else None)
    logger.log(f"  Test Loss: {loss.item():.4f}")

    # Retrieval
    n = min(1000, sig_feats.size(0))
    ret = compute_retrieval_metrics(sig_feats[:n], txt_feats[:n])
    logger.log(f"  I2T: R@1={ret['i2t_R@1']:.1f}%  R@5={ret['i2t_R@5']:.1f}%  R@10={ret['i2t_R@10']:.1f}%")
    logger.log(f"  T2I: R@1={ret['t2i_R@1']:.1f}%  R@5={ret['t2i_R@5']:.1f}%  R@10={ret['t2i_R@10']:.1f}%")

    # Similarity & feature stats
    sim = compute_similarity_stats(sig_feats[:n], txt_feats[:n])
    logger.log(f"  Similarity: diag={sim['sim_diagonal_mean']:.4f}  off-diag={sim['sim_offdiag_mean']:.4f}  gap={sim['sim_gap']:.4f}")

    # t-SNE
    texts = test_ds.get_raw_texts(cfg.tsne_num_samples)
    class_labels = test_ds.get_class_labels(cfg.tsne_num_samples)
    save_tsne_visualization(sig_feats, txt_feats, 'test', cfg.output_dir,
                            texts=texts, class_labels=class_labels)
    logger.log(f"  t-SNE saved to {cfg.output_dir}")

    return {**ret, **sim, 'test_loss': loss.item()}


def eval_zeroshot(model, device, logger):
    logger.log(f"\n{'='*70}")
    logger.log(f"ZERO-SHOT CLASSIFICATION")
    logger.log(f"{'='*70}")

    class_col = getattr(cfg, 'class_column', None)
    if class_col is None:
        logger.log("  SKIPPED: class_column not set in config.")
        return {}

    tokenizer = model.tokenizer
    test_ds = MedicalDataset(cfg.excel_file, tokenizer, data_mode=cfg.data_mode, split='test')
    labels, label_names, valid_idx = get_labels(test_ds)
    if labels is None:
        logger.log(f"  SKIPPED: class_column '{class_col}' not found in data.")
        return {}

    n_classes = len(label_names)
    logger.log(f"  Test samples: {len(test_ds)}, Classes: {n_classes} ({label_names})")

    loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_fn)

    # Extract signal features
    sig_feats, _ = extract_features(model, loader, device)
    sig_feats = sig_feats[valid_idx]  # Unknown 샘플 제외

    # Build class text prompts and encode
    prompts = [f"{name} is present" for name in label_names]
    tokens = tokenizer(prompts)
    if isinstance(tokens, dict):
        tokens = {k: v.to(device) for k, v in tokens.items()}
    else:
        tokens = tokens.to(device)
    with torch.no_grad():
        text_feats = model.encode_text(tokens)  # (n_classes, embed_dim)

    # Classify
    sim = sig_feats @ text_feats.cpu().T  # (N, n_classes)
    probs = F.softmax(sim / 0.07, dim=-1).numpy()
    preds = sim.argmax(dim=-1).numpy()
    y_true = labels.numpy()

    metrics = classification_metrics(y_true, preds, probs, label_names, logger)
    plt.savefig(os.path.join(cfg.output_dir, 'zeroshot_confusion.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return {f'zs_{k}': v for k, v in metrics.items() if v is not None}


def eval_linear_probe(model, device, logger):
    logger.log(f"\n{'='*70}")
    logger.log(f"LINEAR PROBING")
    logger.log(f"{'='*70}")

    class_col = getattr(cfg, 'class_column', None)
    if class_col is None:
        logger.log("  SKIPPED: class_column not set in config.")
        return {}

    tokenizer = model.tokenizer

    # Load all splits
    splits = {}
    for split in ['train', 'val', 'test']:
        try:
            ds = MedicalDataset(cfg.excel_file, tokenizer, data_mode=cfg.data_mode, split=split)
            splits[split] = ds
        except ValueError:
            logger.log(f"  SKIPPED: split '{split}' not found.")
            return {}

    # Collect raw labels from all splits → build unified label2idx
    all_raw = {}
    for split, ds in splits.items():
        raw = ds.get_class_labels()
        if raw is None:
            logger.log(f"  SKIPPED: class_column '{class_col}' not found in data.")
            return {}
        all_raw[split] = raw

    all_classes = set()
    for raw in all_raw.values():
        all_classes.update(raw)
    all_classes.discard("Unknown")
    if not all_classes:
        logger.log(f"  SKIPPED: no valid classes found (all Unknown).")
        return {}
    label_names = sorted(all_classes)
    label2idx = {l: i for i, l in enumerate(label_names)}
    n_classes = len(label_names)
    logger.log(f"  Splits: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    logger.log(f"  Classes: {n_classes} ({label_names})")

    # Extract features for all splits (with unified label mapping, Unknown excluded)
    features, labels_all = {}, {}
    for split, ds in splits.items():
        raw = all_raw[split]
        valid_idx = [i for i, l in enumerate(raw) if l in label2idx]
        labels_all[split] = torch.tensor([label2idx[raw[i]] for i in valid_idx])
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_fn)
        sig_feats, _ = extract_features(model, loader, device)
        features[split] = sig_feats[valid_idx]

    # Train linear head
    embed_dim = features['train'].shape[1]
    head = nn.Sequential(
        nn.Linear(embed_dim, embed_dim),
        nn.ReLU(),
        nn.Linear(embed_dim, n_classes),
    ).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    best_state = None
    patience, max_patience = 0, 10
    max_epochs = 100

    logger.log(f"  Training linear head (max {max_epochs} epochs, patience {max_patience})...")

    for epoch in range(max_epochs):
        # Train
        head.train()
        train_feat = features['train'].to(device)
        train_lbl = labels_all['train'].to(device)
        # Shuffle
        perm = torch.randperm(train_feat.size(0))
        total_loss = 0
        n_batches = 0
        for i in range(0, len(perm), 256):
            idx = perm[i:i+256]
            logits = head(train_feat[idx])
            loss = criterion(logits, train_lbl[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        # Validate
        head.eval()
        with torch.no_grad():
            val_logits = head(features['val'].to(device))
            val_loss = criterion(val_logits, labels_all['val'].to(device)).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if patience >= max_patience:
            logger.log(f"  Early stopped at epoch {epoch+1} (best val_loss={best_val_loss:.4f})")
            break
    else:
        logger.log(f"  Finished {max_epochs} epochs (best val_loss={best_val_loss:.4f})")

    # Evaluate on test
    head.load_state_dict(best_state)
    head.to(device).eval()
    with torch.no_grad():
        test_logits = head(features['test'].to(device))
        probs = F.softmax(test_logits, dim=-1).cpu().numpy()
        preds = test_logits.argmax(dim=-1).cpu().numpy()

    y_true = labels_all['test'].numpy()
    metrics = classification_metrics(y_true, preds, probs, label_names, logger)
    plt.savefig(os.path.join(cfg.output_dir, 'linear_probe_confusion.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return {f'lp_{k}': v for k, v in metrics.items() if v is not None}


# ============================================================================
# Single File Zero-shot
# ============================================================================

def single_file_zeroshot(model, args, device):
    positive = args.positive
    negative = args.negative or f"No {positive.lower()}"
    prompts = [f"{positive} is present", f"{negative} is present"]
    labels = [positive, negative]

    signal_tensor = preprocess_signal(args.input).to(device)
    tokens = model.tokenizer(prompts)
    if isinstance(tokens, dict):
        tokens = {k: v.to(device) for k, v in tokens.items()}
    else:
        tokens = tokens.to(device)

    with torch.no_grad():
        sig_feat = model.encode_signal(signal_tensor)
        txt_feat = model.encode_text(tokens)
        sim = sig_feat @ txt_feat.T
        probs = F.softmax(sim / 0.07, dim=-1).squeeze().cpu()

    pred_idx = probs.argmax().item()
    print(f"\n{'='*50}")
    print(f"Zero-shot Classification")
    print(f"{'='*50}")
    print(f"Input:  {args.input}")
    print(f"Mode:   {cfg.data_mode}\n")
    for i, label in enumerate(labels):
        marker = " <--" if i == pred_idx else ""
        print(f"  {label:30s} {probs[i]*100:6.2f}%{marker}")
    print(f"\nPrediction: {labels[pred_idx]}")
    print(f"{'='*50}\n")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="CLIP Evaluation")
    parser.add_argument("config", help="YAML config file")
    parser.add_argument("--input", default=None, help="Single file for zero-shot inference")
    parser.add_argument("--positive", default=None, help="Positive class name (for --input)")
    parser.add_argument("--negative", default=None, help="Negative class name (for --input)")
    parser.add_argument("--mode", default=None, choices=['zeroshot', 'linear_probe', 'retrieval'],
                        help="Run specific evaluation (default: all)")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path")
    parser.add_argument("--debug", action='store_true', help="Use 10%% of data")
    args = parser.parse_args()

    cfg.load_from_yaml(args.config)
    config_name = os.path.splitext(os.path.basename(args.config))[0]
    cfg.output_dir = f"./logs/{config_name}"
    if args.debug:
        cfg.debug_mode = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)

    checkpoint_path = find_checkpoint(args)
    model = load_model(checkpoint_path, device)

    # Single file mode
    if args.input:
        if not args.positive:
            print("ERROR: --positive is required with --input")
            sys.exit(1)
        single_file_zeroshot(model, args, device)
        return

    # Full evaluation mode
    os.makedirs(cfg.output_dir, exist_ok=True)
    log_path = os.path.join(cfg.output_dir, 'test_log.txt')
    metrics_path = os.path.join(cfg.output_dir, 'test_metrics.csv')
    logger = Logger(log_path, metrics_path, rank=0, fresh_start=True)

    logger.log(f"Checkpoint: {checkpoint_path}")
    logger.log(f"Data mode: {cfg.data_mode} | Text encoder: {cfg.text_encoder_type}")

    all_metrics = {}
    modes = [args.mode] if args.mode else ['retrieval', 'zeroshot', 'linear_probe']

    if 'retrieval' in modes:
        all_metrics.update(eval_retrieval(model, device, logger))
    if 'zeroshot' in modes:
        all_metrics.update(eval_zeroshot(model, device, logger))
    if 'linear_probe' in modes:
        all_metrics.update(eval_linear_probe(model, device, logger))

    logger.log_metrics(0, all_metrics)
    logger.log(f"\n{'='*70}")
    logger.log(f"All results saved to: {cfg.output_dir}")
    logger.log(f"{'='*70}\n")


if __name__ == "__main__":
    main()
