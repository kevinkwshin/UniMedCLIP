"""
Data validation script — checks all signal files before training.

Usage:
    python validate_data.py config/ECGFM_SIGLIP_customViT.yaml
    python validate_data.py config/ECGFM_SIGLIP_customViT.yaml --fix   # save cleaned Excel

Runs the same data loading pipeline as training (MedicalDataset + load_image_universal)
to catch corrupt/missing/wrong-shape files.
"""
import os
import sys
import argparse
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from config import cfg
from data import load_image_universal


def check_single_file(args):
    """Check one file. Returns (idx, path, error_msg) or None if OK."""
    idx, path, data_mode, input_channels = args
    try:
        if not os.path.exists(path):
            return (idx, path, "FileNotFound")
        if os.path.getsize(path) == 0:
            return (idx, path, "EmptyFile (0 bytes)")

        img = load_image_universal(path)

        if data_mode == '1d':
            if img.ndim == 1:
                pass  # (L,) — OK
            elif img.ndim == 2:
                ch = min(img.shape)
                if ch < 1:
                    return (idx, path, f"BadShape {img.shape}")
            else:
                return (idx, path, f"BadNdim={img.ndim}, shape={img.shape}")
        elif data_mode == '2d':
            if img.ndim < 2:
                return (idx, path, f"BadNdim={img.ndim}, shape={img.shape}")
        elif data_mode == '3d':
            if img.ndim < 3:
                return (idx, path, f"BadNdim={img.ndim}, shape={img.shape}")

        if np.isnan(img).all():
            return (idx, path, "AllNaN")

        return None
    except Exception as e:
        return (idx, path, f"{type(e).__name__}: {e}")


def main():
    parser = argparse.ArgumentParser(description='Validate dataset files')
    parser.add_argument('config', type=str, help='Path to config YAML file')
    parser.add_argument('--fix', action='store_true', help='Save cleaned Excel with corrupt rows removed')
    parser.add_argument('--workers', type=int, default=None, help='Number of parallel workers')
    args = parser.parse_args()

    cfg.load_from_yaml(args.config)

    import pandas as pd
    df = pd.read_excel(cfg.excel_file)
    path_col = cfg.signal_path_column
    data_root = getattr(cfg, 'data_root', None) or getattr(cfg, 'image_root', '') or ''

    print(f"{'='*60}")
    print(f"Data Validation")
    print(f"{'='*60}")
    print(f"  Excel: {cfg.excel_file}")
    print(f"  Total rows: {len(df)}")
    print(f"  Mode: {cfg.data_mode}, Channels: {cfg.input_channels}")
    print()

    # Build (idx, full_path) list
    tasks = []
    for i, row in df.iterrows():
        p = str(row[path_col])
        if data_root and not os.path.isabs(p):
            p = os.path.join(data_root, p)
        tasks.append((i, p, cfg.data_mode, cfg.input_channels))

    n_workers = args.workers or min(cpu_count(), 16)
    print(f"  Scanning {len(tasks)} files with {n_workers} workers...")

    errors = []
    with Pool(n_workers) as pool:
        for result in tqdm(pool.imap_unordered(check_single_file, tasks, chunksize=256),
                           total=len(tasks), desc="Validating"):
            if result is not None:
                errors.append(result)

    print(f"\n{'='*60}")
    print(f"Results: {len(errors)} errors / {len(tasks)} files ({len(errors)/len(tasks)*100:.2f}%)")
    print(f"{'='*60}")

    if errors:
        # Save error list
        log_path = os.path.join(cfg.output_dir, 'corrupt_files.txt')
        os.makedirs(cfg.output_dir, exist_ok=True)
        with open(log_path, 'w') as f:
            for idx, path, msg in sorted(errors):
                f.write(f"{idx}\t{path}\t{msg}\n")
        print(f"\nError log saved: {log_path}")

        # Show first 20
        print(f"\nFirst {min(20, len(errors))} errors:")
        for idx, path, msg in sorted(errors)[:20]:
            print(f"  [{idx}] {msg} — {path}")

        if args.fix:
            bad_indices = {idx for idx, _, _ in errors}
            df_clean = df.drop(index=list(bad_indices)).reset_index(drop=True)
            backup = cfg.excel_file.replace('.xlsx', '_backup.xlsx')
            df.to_excel(backup, index=False)
            df_clean.to_excel(cfg.excel_file, index=False)
            print(f"\n  Backup: {backup}")
            print(f"  Cleaned Excel saved: {cfg.excel_file} ({len(df_clean)} rows, removed {len(bad_indices)})")
    else:
        print("\n  All files OK!")


if __name__ == '__main__':
    main()
