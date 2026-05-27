"""Per-trial frequency-curve plots for a single window.

Reads the cached word lists written by `pipeline analyze` so plotting is fast:
    tables/per_trial/{tag}_seed{seed}.json

For the requested window-year (default 2022) and each provided seed, writes
two figures + a text dump of the word list:
    plots/{tag}_year{year}_seed{seed}_raf_style.png
    plots/{tag}_year{year}_seed{seed}_nonraf_style.png
    plots/{tag}_year{year}_seed{seed}_words.txt

Curves are normalized to the initial quarter (1.0 = start), matching the
notebook plot.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import analysis, config, raf


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", type=str, required=True)
    parser.add_argument("--judge", type=str, default=config.DEFAULT_JUDGE)
    parser.add_argument("--rise", type=float, default=config.RISE_THRESH)
    parser.add_argument("--fall", type=float, default=config.FALL_THRESH)
    parser.add_argument("--max-sign-changes", type=int,
                        default=config.MAX_SIGN_CHANGES)
    parser.add_argument("--year", type=int, default=config.TARGET_PLOT_YEAR)


def _read_words(tag: str, seed: int, year: int) -> dict | None:
    """Read cached RAF word lists for one trial; None if missing."""
    path = config.TABLES_DIR / "per_trial" / f"{tag}_seed{seed}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data.get(str(year))


def _plot_curves(df: pd.DataFrame, words: list[str], freq_cols: list[str],
                 quarters: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))

    available = [w for w in words if not df[df["word"] == w].empty]
    sampled = random.sample(available, min(4, len(available)))

    for word in sampled:
        row = df[df["word"] == word]
        vals = row[freq_cols].values[0].astype(float).copy()
        init = vals[0] if vals[0] > 0 else 1e-6
        vals = vals / init
        ax.plot(quarters, vals, linewidth=4.5, label=word)

    if sampled:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                  fontsize=30, ncol=2, frameon=False,
                  columnspacing=1.5, handlelength=1.8, handletextpad=0.6)

    ax.axhline(y=1.0, color="black", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_ylabel("Frequency relative to start", fontsize=32)
    ax.tick_params(axis="x", rotation=45, labelsize=26)
    ax.tick_params(axis="y", labelsize=26)
    ax.set_box_aspect(0.55)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    tag = analysis._config_tag(args.judge, args.rise, args.fall,
                               args.max_sign_changes)

    for seed in seeds:
        word_data = _read_words(tag, seed, args.year)
        if word_data is None:
            print(f"seed={seed}: no cached word list at "
                  f"{config.TABLES_DIR / 'per_trial' / f'{tag}_seed{seed}.json'} "
                  f"— run `pipeline analyze` first.")
            continue

        df = raf.load_window(seed, args.year).head(config.TOP_N_WORDS)
        freq_cols = raf.freq_columns(df)
        quarters = raf.quarter_labels(df)

        raf_style_words = word_data["raf_style_words"]
        nonraf_style_words = word_data["nonraf_style_words"]

        # Plot 1: rise-and-fall style words
        out_raf = config.PLOTS_DIR / f"{tag}_year{args.year}_seed{seed}_raf_style.png"
        _plot_curves(df, raf_style_words, freq_cols, quarters, out_raf)

        # Plot 2: non-rise-and-fall style words
        out_nonraf = (config.PLOTS_DIR /
                      f"{tag}_year{args.year}_seed{seed}_nonraf_style.png")
        _plot_curves(df, nonraf_style_words, freq_cols, quarters, out_nonraf)

        # Word list dump
        words_path = (config.PLOTS_DIR /
                      f"{tag}_year{args.year}_seed{seed}_words.txt")
        with open(words_path, "w") as f:
            f.write(f"# seed={seed} judge={args.judge} year={args.year}\n")
            f.write(f"# rise={args.rise} fall={args.fall} "
                    f"max_sign_changes={args.max_sign_changes}\n\n")
            f.write(f"Rise-and-fall style words ({len(raf_style_words)}):\n")
            for w in sorted(raf_style_words):
                f.write(f"  {w}\n")
            f.write(f"\nNon rise-and-fall style words ({len(nonraf_style_words)}):\n")
            for w in sorted(nonraf_style_words):
                f.write(f"  {w}\n")

        print(f"seed={seed}: wrote {out_raf.name}, {out_nonraf.name}, "
              f"{words_path.name}  "
              f"(RAF style={len(raf_style_words)}, "
              f"non-RAF style={len(nonraf_style_words)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_args(p)
    run(p.parse_args())
