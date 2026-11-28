"""Command-line entry point for the CSE382 City Hotel project.

Usage:
    python main.py analyze                       # load + verify + EDA -> outputs/eda/
    python main.py analyze --out-dir some/dir    # custom output folder
    python main.py preprocess --task all         # clean, engineer features, split & save pipelines
    python main.py preprocess --task regression  # task-specific preprocessing
    python main.py cluster --algorithm kmeans    # K-Means clustering baseline
    python main.py regress --model linear        # Linear Regression baseline (ADR)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.clustering import kmeans_baseline
from src.data import loader
from src.data.split import split_data
from src.eda.eda import run_eda
from src.features.engineering import add_features
from src.preprocessing.cleaning import clean_common, clean_for_regression
from src.preprocessing.pipeline import get_pipeline_for_task, save_preprocessor
from src.regression import linear_baseline

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def cmd_analyze(args: argparse.Namespace) -> int:
    df = loader.load(args.data)
    print(f"Loaded {args.data}: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    ok = loader.print_verification(loader.verify(df))

    print(f"\nRunning EDA -> {args.out_dir}")
    written = run_eda(df, args.out_dir)
    n_tables = sum(p.suffix == ".csv" for p in written)
    n_figs = sum(p.suffix == ".png" for p in written)
    print(f"Wrote {n_tables} tables and {n_figs} figures:")
    for p in written:
        print(f"  {p.relative_to(PROJECT_ROOT) if p.is_relative_to(PROJECT_ROOT) else p}")
    return 0 if ok else 1


def cmd_preprocess(args: argparse.Namespace) -> int:
    df_raw = loader.load(args.data)
    tasks = (
        ["regression", "classification", "clustering"]
        if args.task == "all"
        else [args.task]
    )

    for task in tasks:
        print(f"\n{'='*60}")
        print(f"Executing Preprocessing & Splitting Pipeline: {task.upper()}")
        print(f"{'='*60}")

        # 1. Clean data
        df = clean_common(df_raw, verbose=True)
        if task == "regression":
            df = clean_for_regression(df, verbose=True)

        # 2. Add features
        df = add_features(df)

        # 3. Split data (80% train / 20% test, stratified for classification)
        X_train, X_test, y_train, y_test = split_data(
            df,
            task=task,
            test_size=args.test_size,
            random_state=args.seed,
        )
        print(f"Split results: Train={len(X_train):,} rows, Test={len(X_test):,} rows")

        # 4. Build and fit pipeline strictly on X_train (Zero Data Leakage)
        pipeline = get_pipeline_for_task(task)
        print("Fitting ColumnTransformer strictly on X_train...")
        X_train_trans = pipeline.fit_transform(X_train)
        X_test_trans = pipeline.transform(X_test)
        print(
            f"Preprocessed matrix shapes: "
            f"X_train={X_train_trans.shape}, X_test={X_test_trans.shape}"
        )

        # 5. Save reusable artifact
        artifact_path = args.artifact_dir / f"preprocessor_{task}.pkl"
        save_preprocessor(pipeline, artifact_path)

    print(f"\nAll preprocessing pipelines completed successfully.")
    return 0


def cmd_cluster(args: argparse.Namespace) -> int:
    df = loader.load(args.data)
    # only K-Means for Milestone 1, more algorithms come in Milestone 2
    if args.algorithm == "kmeans":
        kmeans_baseline.run(df, k=args.k, out_dir=args.out_dir, artifact_dir=args.artifact_dir)
    return 0
def cmd_regress(args: argparse.Namespace) -> int:
    df = loader.load(args.data)
    # only Linear Regression for Milestone 1, more models come in Milestone 2
    if args.model == "linear":
        linear_baseline.run(
            df,
            out_dir=args.out_dir,
            artifact_dir=args.artifact_dir,
            eval_test=args.eval_test,
            test_size=args.test_size,
            seed=args.seed,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CSE382 City Hotel (H2) project")
    sub = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_ana = sub.add_parser("analyze", help="load, verify and run EDA on H2.csv")
    p_ana.add_argument(
        "--data",
        type=Path,
        default=loader.RAW_PATH,
        help="path to H2.csv (downloaded if missing)",
    )
    p_ana.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "eda",
        help="where to write EDA tables and figures",
    )
    p_ana.set_defaults(func=cmd_analyze)

    # preprocess
    p_pre = sub.add_parser(
        "preprocess",
        help="clean, engineer features, split data and fit/save preprocessing pipelines",
    )
    p_pre.add_argument(
        "--task",
        choices=["regression", "classification", "clustering", "all"],
        default="all",
        help="which task pipeline to build",
    )
    p_pre.add_argument(
        "--data",
        type=Path,
        default=loader.RAW_PATH,
        help="path to H2.csv",
    )
    p_pre.add_argument(
        "--artifact-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="directory to save fitted preprocessor artifacts",
    )
    p_pre.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="fraction of data held out for test set (default 0.20)",
    )
    p_pre.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for reproducible splitting (default 42)",
    )
    p_pre.set_defaults(func=cmd_preprocess)

    # cluster
    p_clu = sub.add_parser("cluster", help="run the clustering baseline")
    p_clu.add_argument("--algorithm", choices=["kmeans"], default="kmeans")
    p_clu.add_argument("--k", type=int, default=8, help="number of clusters (default 8)")
    p_clu.add_argument("--data", type=Path, default=loader.RAW_PATH, help="path to H2.csv")
    p_clu.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "clustering",
        help="where to write clustering tables and figures",
    )
    p_clu.add_argument("--artifact-dir", type=Path, default=ARTIFACTS_DIR)
    p_clu.set_defaults(func=cmd_cluster)

    # regress
    p_reg = sub.add_parser("regress", help="run the ADR regression baseline")
    p_reg.add_argument("--model", choices=["linear"], default="linear")
    p_reg.add_argument("--data", type=Path, default=loader.RAW_PATH, help="path to H2.csv")
    p_reg.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "regression",
        help="where to write regression tables and figures",
    )
    p_reg.add_argument("--artifact-dir", type=Path, default=ARTIFACTS_DIR)
    p_reg.add_argument("--test-size", type=float, default=0.20,
                       help="fraction held out as test set (default 0.20, same as preprocess)")
    p_reg.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p_reg.add_argument(
        "--eval-test",
        action="store_true",
        help="score the untouched test split once (keep off until the final evaluation)",
    )
    p_reg.set_defaults(func=cmd_regress)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
