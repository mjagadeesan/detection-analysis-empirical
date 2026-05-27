"""CLI dispatcher for the arXiv rolling-window pipeline.

Usage:
    python -m pipeline sample  --seed 0
    python -m pipeline judge   --seed 0 --judge gpt-5-nano-2025-08-07
    python -m pipeline analyze --seeds 0,1,2,3,4 --judge gpt-5-nano-2025-08-07
    python -m pipeline plot    --seeds 0,1,2,3,4 --judge gpt-5-nano-2025-08-07 --year 2022

Ablations: just re-run `analyze` (and `plot`) with --rise / --fall /
--max-sign-changes / --judge changed. Each config writes its own
tables/{tag}_combined.{csv,tex} so prior runs aren't clobbered.
"""
from __future__ import annotations

import argparse

from . import analysis, judge, plot_counts, plot_window, sample, wordtable


def main() -> None:
    parser = argparse.ArgumentParser(prog="pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sample.add_args(sub.add_parser("sample", help="Sample papers, write per-window logpmf CSVs."))
    judge.add_args(sub.add_parser("judge", help="LLM-classify top-N words for a (seed, judge)."))
    analysis.add_args(sub.add_parser("analyze", help="Per-trial + combined RAF tables."))
    plot_window.add_args(sub.add_parser("plot", help="Per-trial RAF style word plots."))
    plot_counts.add_args(sub.add_parser("plot-counts", help="Line plot of per-window counts from the combined table."))
    wordtable.add_args(sub.add_parser("wordtable", help="LaTeX table of per-window word lists."))

    args = parser.parse_args()
    {
        "sample": sample.run,
        "judge": judge.run,
        "analyze": analysis.run,
        "plot": plot_window.run,
        "plot-counts": plot_counts.run,
        "wordtable": wordtable.run,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
