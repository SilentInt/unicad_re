#!/usr/bin/env python3
"""Run Galaxy on ADBench datasets and save results to CSV.

Standalone — does not depend on the ADBench package. Loads data from
.npz or .csv files, splits into train/test, runs Galaxy, and evaluates
with AUC-ROC / AUC-PR.

Usage
-----
    # Default: all Classical .npz files under data/
    uv run python scripts/run_benchmark.py --data-dir data

    # Specific datasets by name (looked up in data-dir/subdir)
    uv run python scripts/run_benchmark.py \
        --data-dir data --datasets 2_annthyroid,38_thyroid

    # Specific datasets by full path
    uv run python scripts/run_benchmark.py \
        --datasets data/Classical/2_annthyroid.npz,data/Classical/38_thyroid.npz

    # CV datasets
    uv run python scripts/run_benchmark.py \
        --data-dir data --subdir CV_by_ResNet18

    # CSV files (expects a 'y' column, rest are features)
    uv run python scripts/run_benchmark.py \
        --datasets my_data.csv --format csv

    # GPU with custom params
    uv run python scripts/run_benchmark.py \
        --data-dir data --device cuda --n-clusters 10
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

from unicad_re.adapter import GalaxyADBench  # noqa: E402, I001


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_npz(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load X, y from an ADBench .npz file."""
    data = np.load(path, allow_pickle=True)
    X: np.ndarray = data["X"]
    y: np.ndarray = data["y"]
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if y.ndim > 1:
        y = y.ravel()
    return X, y


def load_csv(path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Load X, y from a CSV file.

    If the CSV has a 'y' column it is used as labels (0=normal, 1=anomaly).
    All other columns become features. If no 'y' column exists, returns
    y=None (metrics will be skipped).
    """
    df = pd.read_csv(path)
    if "y" in df.columns:
        y = df["y"].to_numpy(dtype=float)
        X = df.drop(columns=["y"]).to_numpy(dtype=float)
    else:
        y = None
        X = df.to_numpy(dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X, y


def load_data(path: str, fmt: str = "npz") -> tuple[np.ndarray, np.ndarray | None]:
    """Load dataset from file, dispatching by format."""
    if fmt == "csv":
        return load_csv(path)
    return load_npz(path)


def resolve_datasets(
    datasets_arg: str | None,
    data_dir: str,
    subdir: str,
    fmt: str,
) -> list[str]:
    """Resolve --datasets argument to a list of file paths.

    Supports:
      - Comma-separated dataset names: "2_annthyroid,38_thyroid"
      - Comma-separated file paths: "/path/to/a.npz,/path/to/b.npz"
      - None (scan data_dir/subdir/*.{npz,csv})
    """
    if datasets_arg is None:
        ext = "csv" if fmt == "csv" else "npz"
        pattern = os.path.join(data_dir, subdir, f"*.{ext}")
        files = sorted(glob.glob(pattern))
        if not files:
            print(f"No .{ext} files found at {pattern}")
            print(
                "Download ADBench datasets with: "
                "uv run python scripts/download_data.py --output data"
            )
            sys.exit(1)
        return files

    results: list[str] = []
    for item in datasets_arg.split(","):
        item = item.strip()
        if os.path.isfile(item):
            # Full path given
            results.append(item)
        else:
            # Dataset name — look up in data_dir/subdir
            ext = "csv" if fmt == "csv" else "npz"
            candidate = os.path.join(data_dir, subdir, f"{item}.{ext}")
            if os.path.isfile(candidate):
                results.append(candidate)
            else:
                print(f"Dataset not found: {item} (tried {candidate})")
                sys.exit(1)

    if not results:
        print("No datasets resolved from --datasets argument")
        sys.exit(1)

    return results


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def run_single_dataset(
    path: str,
    seed: int = 42,
    test_size: float = 0.3,
    fmt: str = "npz",
    **clf_kwargs: object,
) -> dict:
    """Run Galaxy on a single dataset file."""
    dataset_name = os.path.splitext(os.path.basename(path))[0]

    X, y = load_data(path, fmt=fmt)

    anomaly_ratio = float(y.mean()) if y is not None else float("nan")

    # Train/test split
    if y is not None:
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                shuffle=True,
                stratify=y,
                random_state=seed,
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                shuffle=True,
                random_state=seed,
            )
    else:
        # No labels — simple split, skip metrics
        X_train, X_test = train_test_split(
            X, test_size=test_size, shuffle=True, random_state=seed
        )
        y_train = None
        y_test = None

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
    if y_test is not None:
        aucroc = roc_auc_score(y_test, scores)
        aucpr = average_precision_score(y_test, scores)
    else:
        aucroc = float("nan")
        aucpr = float("nan")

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
    data_paths: list[str],
    output_csv: str,
    seed: int = 42,
    max_workers: int = 1,
    fmt: str = "npz",
    **clf_kwargs: object,
) -> pd.DataFrame:
    """Run Galaxy on all given dataset paths."""
    print(f"Running on {len(data_paths)} dataset(s)")

    results: list[dict] = []
    errors: list[str] = []

    if max_workers <= 1:
        for path in tqdm(data_paths, desc="Running benchmark"):
            try:
                result = run_single_dataset(path, seed=seed, fmt=fmt, **clf_kwargs)
                results.append(result)
                print(
                    f"  {result['dataset']}: "
                    f"AUC-ROC={result['aucroc']:.4f}, "
                    f"AUC-PR={result['aucpr']:.4f}, "
                    f"fit={result['time_fit']:.1f}s"
                )
            except Exception as e:
                name = os.path.splitext(os.path.basename(path))[0]
                errors.append(f"{name}: {e}")
                print(f"  ERROR {name}: {e}")
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_path = {
                executor.submit(
                    run_single_dataset, p, seed=seed, fmt=fmt, **clf_kwargs
                ): p
                for p in data_paths
            }
            for future in tqdm(
                as_completed(future_to_path),
                total=len(data_paths),
                desc="Running benchmark",
            ):
                path = future_to_path[future]
                try:
                    results.append(future.result())
                except Exception as e:
                    name = os.path.splitext(os.path.basename(path))[0]
                    errors.append(f"{name}: {e}")

    results.sort(key=lambda r: r["dataset"])
    df = pd.DataFrame(results)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nResults saved to {output_csv}")

    if errors:
        print(f"\n{len(errors)} dataset(s) failed:")
        for err in errors:
            print(f"  {err}")

    if len(df) > 0:
        valid = df.dropna(subset=["aucroc"])
        if len(valid) > 0:
            print(f"\n--- Summary ({len(valid)}/{len(data_paths)} datasets) ---")
            print(
                f"  AUC-ROC: mean={valid['aucroc'].mean():.4f}, "
                f"std={valid['aucroc'].std():.4f}"
            )
            print(
                f"  AUC-PR:  mean={valid['aucpr'].mean():.4f}, "
                f"std={valid['aucpr'].std():.4f}"
            )
            print(f"  Fit time: mean={valid['time_fit'].mean():.1f}s")

    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Galaxy on ADBench datasets")

    # Data source
    source = parser.add_argument_group("Data source")
    source.add_argument(
        "--data-dir",
        default="data",
        help="Root data directory (default: data)",
    )
    source.add_argument(
        "--subdir",
        default="Classical",
        help="Subdirectory under data-dir (default: Classical). "
        "Common: Classical, CV_by_ResNet18, NLP_by_BERT",
    )
    source.add_argument(
        "--datasets",
        default=None,
        help="Comma-separated dataset names or file paths. "
        "Names are resolved under data-dir/subdir/; "
        "paths are used as-is. "
        'E.g. "2_annthyroid,38_thyroid" or "/path/to/a.npz"',
    )
    source.add_argument(
        "--format",
        choices=["npz", "csv"],
        default="npz",
        help="Dataset file format (default: npz). CSV expects a 'y' column for labels.",
    )

    # Output
    output_grp = parser.add_argument_group("Output")
    output_grp.add_argument(
        "--output",
        default="results/galaxy_results.csv",
        help="Output CSV path (default: results/galaxy_results.csv)",
    )

    # Execution
    exec_grp = parser.add_argument_group("Execution")
    exec_grp.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    exec_grp.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Parallel workers (default: 1, sequential)",
    )

    # GalaxyConfig overrides
    cfg_grp = parser.add_argument_group("Galaxy config overrides")
    cfg_grp.add_argument("--n-clusters", type=int, default=None)
    cfg_grp.add_argument("--em-iters", type=int, default=None)
    cfg_grp.add_argument("--score-type", choices=["scalar", "vector"], default=None)
    cfg_grp.add_argument(
        "--preprocess",
        choices=["z-score", "row-norm", "none"],
        default=None,
    )
    cfg_grp.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    cfg_grp.add_argument("--pretrain-epochs", type=int, default=None)
    cfg_grp.add_argument("--finetune-steps", type=int, default=None)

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

    # Resolve dataset paths
    data_paths = resolve_datasets(
        datasets_arg=args.datasets,
        data_dir=args.data_dir,
        subdir=args.subdir,
        fmt=args.format,
    )

    warnings.filterwarnings("ignore")
    run_benchmark(
        data_paths=data_paths,
        output_csv=args.output,
        seed=args.seed,
        max_workers=args.max_workers,
        fmt=args.format,
        **clf_kwargs,
    )


if __name__ == "__main__":
    main()
