"""Command-line entry point for synthetic ring-road macro experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from .artifacts import load_metrics
from .experiment import (
    DEFAULT_OUTPUT_DIR,
    export_saved_pufferdrive_dataset,
    plot_saved_experiment,
    run_default_experiment,
    score_saved_experiment,
    simulate_default_experiment,
)
from .pufferdrive import DEFAULT_PUFFERDRIVE_OUTPUT_DIR
from .scoring import PRIMARY_METRICS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and evaluate deterministic synthetic ring-road fields."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("run", "simulate, score, validate, and plot"),
        ("simulate", "generate and save fields and trajectories"),
        ("score", "score an existing saved field archive"),
        ("plot", "regenerate figures from saved arrays and metrics"),
        ("export-pufferdrive", "export saved 10 Hz trajectories to PufferDrive"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument(
            "--output-dir",
            type=Path,
            default=DEFAULT_OUTPUT_DIR,
            help=f"artifact directory (default: {DEFAULT_OUTPUT_DIR})",
        )
        if name in {"run", "plot"}:
            command.add_argument(
                "--animate",
                action="store_true",
                help="also render the optional GIF (disabled by default)",
            )
        if name == "export-pufferdrive":
            command.add_argument(
                "--dataset-dir",
                type=Path,
                default=DEFAULT_PUFFERDRIVE_OUTPUT_DIR,
                help=(
                    "PufferDrive dataset directory "
                    f"(default: {DEFAULT_PUFFERDRIVE_OUTPUT_DIR})"
                ),
            )
    return parser


def _print_scores(rows: list[dict[str, object]]) -> None:
    keys = [spec["key"] for spec in PRIMARY_METRICS]
    print("variant," + ",".join(keys))
    for row in rows:
        values = ",".join(f"{float(row[key]):.6g}" for key in keys)
        print(f"{row['variant_key']},{values}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "simulate":
        simulate_default_experiment(args.output_dir)
        print(f"Saved simulations to {args.output_dir}")
    elif args.command == "score":
        rows, _ = score_saved_experiment(args.output_dir)
        _print_scores(rows)
        print(f"Saved metrics to {args.output_dir}")
    elif args.command == "plot":
        figures, animation = plot_saved_experiment(
            args.output_dir, animate=args.animate
        )
        for path in figures:
            print(path)
        if animation is not None:
            print(animation)
    elif args.command == "export-pufferdrive":
        paths = export_saved_pufferdrive_dataset(
            args.output_dir, dataset_dir=args.dataset_dir
        )
        print(f"Exported {len(paths)} PufferDrive scenarios to {args.dataset_dir}")
    else:
        artifacts = run_default_experiment(
            args.output_dir, animate=args.animate
        )
        rows = load_metrics(args.output_dir)
        _print_scores(rows)
        print(f"Saved complete experiment to {artifacts.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
