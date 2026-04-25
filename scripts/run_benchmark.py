#!/usr/bin/env python3
"""Run Galaxy on ADBench Classical datasets and save results to CSV.

This script is standalone — it does not depend on the ADBench package.
It loads .npz files (with keys 'X' and 'y'), splits into train/test,
runs Galaxy, and evaluates with AUC-ROC / AUC-PR.

Usage
-----
    uv run python scripts/run_benchmark.py --data-dir ../UniCAD/data

    # Custom parameters
    uv run python scripts/run_benchmark.py \
        --data-dir ../UniCAD/data \
        --n-clusters 10 \
        --em-iters 3 \
        --score-type vector \
        --output results/galaxy_results.csv
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Allow running from project root without installation
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unicad_re.adapter import GalaxyADBench  # noqa: E402


def run_single_dataset(
    npz_path: str,
    seed: int = 42,
    test_size: float = 0.3,
    **clf_kwargs: object,
) -> dict:
    """Run Galaxy on a single .npz dataset.

    Returns a dict with keys: dataset, model, aucroc, aucpr,
    time_fit, time_infer, n_train, n_test, n_features, anomaly_ratio.
    """
    dataset_name = os.path.splitext(os.path.basename(npz_path))[0]

    data = np.load(npz_path, allow_pickle=True)
    X: np.ndarray = data["X"]
    y: np.ndarray = data["y"]

    # Ensure 2D
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if y.ndim > 1:
        y = y.ravel()

    anomaly_ratio = float(y.sum()) / len(y)

    # Train/test split (matches ADBench DataGenerator: 70/30, stratified)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=True, stratify=y, random_state=seed
        )
    except ValueError:
        # Stratification may fail if a class has too few samples
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=True, random_state=seed
        )

    # Fit
    clf = GalaxyADBench(seed=seed, **clf_kwargs)
    t0 = time.time()
    clf.fit(X_train, y_train)
    time_fit = time.time() - t0

    # Predict
    t0 = time.time()
    scores = clf.predict_score(X_test)
    time_infer = time.time() - t0

    # Evaluate
    aucroc = roc_auc_score(y_test, scores)
    aucpr = average_precision_score(y_test, scores)

    return {
        "dataset": dataset_name,
        "model": clf.model_name,
        "aucroc": aucroc,
        "aucpr": aucpr,
        "time_fit": time_fit,
        "time_infer": time_infer,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": X.shape[1],
        "anomaly_ratio": anomaly_ratio,
    }


def run_benchmark(
    data_dir: str,
    output_csv: str,
    seed: int = 42,
    max_workers: int = 1,
    **clf_kwargs: object,
) -> pd.DataFrame:
    """Run Galaxy on all Classical datasets under data_dir."""
    pattern = os.path.join(data_dir, "Classical", "*.npz")
    npz_files = sorted(glob.glob(pattern))

    if not npz_files:
        print(f"No .npz files found at {pattern}")
        print("Download ADBench Classical datasets first:")
        print(
            "  https://github.com/Minqi824/ADBench/tree/main/adbench/datasets/Classical"
        )
        sys.exit(1)

    print(f"Found {len(npz_files)} datasets in {data_dir}/Classical/")

    results: list[dict] = []
    errors: list[str] = []

    if max_workers <= 1:
        # Sequential execution
        for npz_file in tqdm(npz_files, desc="Running benchmark"):
            try:
                result = run_single_dataset(npz_file, seed=seed, **clf_kwargs)
                results.append(result)
                print(
                    f"  {result['dataset']}: "
                    f"AUC-ROC={result['aucroc']:.4f}, AUC-PR={result['aucpr']:.4f}, "
                    f"fit={result['time_fit']:.1f}s"
                )
            except Exception as e:
                dataset_name = os.path.splitext(os.path.basename(npz_file))[0]
                errors.append(f"{dataset_name}: {e}")
                print(f"  ERROR {dataset_name}: {e}")
    else:
        # Parallel execution
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {
                executor.submit(run_single_dataset, f, seed=seed, **clf_kwargs): f
                for f in npz_files
            }
            for future in tqdm(
                as_completed(future_to_file),
                total=len(npz_files),
                desc="Running benchmark",
            ):
                npz_file = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    dataset_name = os.path.splitext(os.path.basename(npz_file))[0]
                    errors.append(f"{dataset_name}: {e}")

    # Sort by dataset name for consistent output
    results.sort(key=lambda r: r["dataset"])

    df = pd.DataFrame(results)

    # Save
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nResults saved to {output_csv}")

    if errors:
        print(f"\n{len(errors)} datasets failed:")
        for err in errors:
            print(f"  {err}")

    # Summary
    if len(df) > 0:
        print(f"\n--- Summary ({len(df)}/{len(npz_files)} datasets) ---")
        print(
            f"  AUC-ROC: mean={df['aucroc'].mean():.4f}, std={df['aucroc'].std():.4f}"
        )
        print(f"  AUC-PR:  mean={df['aucpr'].mean():.4f}, std={df['aucpr'].std():.4f}")
        print(f"  Fit time: mean={df['time_fit'].mean():.1f}s")

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Galaxy on ADBench Classical datasets"
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Root data directory containing Classical/ subfolder (default: data)",
    )
    parser.add_argument(
        "--output",
        default="results/galaxy_results.csv",
        help="Output CSV path (default: results/galaxy_results.csv)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Parallel workers (default: 1, sequential)",
    )

    # GalaxyConfig overrides
    parser.add_argument("--n-clusters", type=int, default=None)
    parser.add_argument("--em-iters", type=int, default=None)
    parser.add_argument("--score-type", choices=["scalar", "vector"], default=None)
    parser.add_argument(
        "--preprocess",
        choices=["z-score", "row-norm", "none"],
        default=None,
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--pretrain-epochs", type=int, default=None)
    parser.add_argument("--finetune-steps", type=int, default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Build clf_kwargs from non-None CLI args
    clf_kwargs: dict = {}
    arg_map = {
        "n_clusters": args.n_clusters,
        "em_iters": args.em_iters,
        "score_type": args.score_type,
        "preprocess": args.preprocess,
        "device": args.device,
        "pretrain_epochs": args.pretrain_epochs,
        "finetune_steps": args.finetune_steps,
    }
    for key, val in arg_map.items():
        if val is not None:
            clf_kwargs[key] = val

    warnings.filterwarnings("ignore")
    run_benchmark(
        data_dir=args.data_dir,
        output_csv=args.output,
        seed=args.seed,
        max_workers=args.max_workers,
        **clf_kwargs,
    )


if __name__ == "__main__":
    main()
