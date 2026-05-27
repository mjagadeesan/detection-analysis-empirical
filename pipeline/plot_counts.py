"""Line plot of per-window counts from the combined table.

Reads `tables/{tag}_combined.csv` (written by `pipeline analyze`) and draws
four lines across windows:
    Style (RTF)  — n_raf_style
    Topic (RTF)  — n_raf_nonstyle
    Style (all)  — n_style
    Topic (all)  — n_topic

Error bars (±SEM) are drawn when n_trials > 1.

Output: plots/{tag}_counts.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import analysis, config


SERIES = [
    ("Style (RTF)",  "n_raf_style",     "-"),
    ("Topic (RTF)",  "n_raf_nonstyle",  ":"),
    ("Style (all)",  "n_style",         ":"),
    ("Topic (all)",  "n_topic",         ":"),
]


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge", type=str, default=config.DEFAULT_JUDGE)
    parser.add_argument("--rise", type=float, default=config.RISE_THRESH)
    parser.add_argument("--fall", type=float, default=config.FALL_THRESH)
    parser.add_argument("--max-sign-changes", type=int,
                        default=config.MAX_SIGN_CHANGES)


def _plot(df: pd.DataFrame, out_path: Path) -> None:
    has_sem = (df["n_trials"] > 1).any()
    x = df["window"].tolist()

    fig, ax = plt.subplots(figsize=(9, 7))
    for label, col, ls in SERIES:
        y = df[f"{col}_mean"].values
        if has_sem:
            yerr = 2 * df[f"{col}_sem"].values
            ax.errorbar(x, y, yerr=yerr, marker="o", linewidth=4,
                        linestyle=ls, capsize=3, label=label)
        else:
            ax.plot(x, y, marker="o", linewidth=4, linestyle=ls, label=label)

    ax.set_xlabel("Window", fontsize=22)
    ax.set_ylabel("Count (top-100 words)", fontsize=22)
    ax.tick_params(axis="x", rotation=45, labelsize=18)
    ax.tick_params(axis="y", labelsize=18)
    ax.legend(fontsize=18, frameon=False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = analysis._config_tag(args.judge, args.rise, args.fall,
                               args.max_sign_changes)
    csv_path = config.TABLES_DIR / f"{tag}_combined.csv"
    if not csv_path.exists():
        print(f"No combined CSV at {csv_path} — run `pipeline analyze` first.")
        return

    df = pd.read_csv(csv_path).sort_values("window_start_year").reset_index(drop=True)
    out_path = config.PLOTS_DIR / f"{tag}_counts.png"
    _plot(df, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_args(p)
    run(p.parse_args())
