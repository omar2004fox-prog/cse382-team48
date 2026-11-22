"""Command-line entry point for the CSE382 City Hotel project.

Usage:
    python main.py analyze                       # load + verify + EDA -> outputs/eda/
    python main.py analyze --out-dir some/dir    # custom output folder
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data import loader
from src.eda.eda import run_eda

PROJECT_ROOT = Path(__file__).resolve().parent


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CSE382 City Hotel (H2) project")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="load, verify and run EDA on H2.csv")
    p.add_argument("--data", type=Path, default=loader.RAW_PATH,
                   help="path to H2.csv (downloaded if missing)")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "eda",
                   help="where to write EDA tables and figures")
    p.set_defaults(func=cmd_analyze)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
