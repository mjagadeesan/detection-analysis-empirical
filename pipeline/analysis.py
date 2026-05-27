"""Per-trial rise-and-fall tables + aggregated mean ± SEM table across seeds.

For each (seed, judge, rise, fall, sc) it writes:
    tables/per_trial/{tag}_seed{seed}.csv      (one row per window)
    tables/per_trial/{tag}_seed{seed}.json     (rise-and-fall word lists)

For the aggregate it writes:
    tables/{tag}_combined.csv                  (mean / sem / n per cell)
    tables/{tag}_combined.tex                  (LaTeX, mean ± SEM per cell)

`tag` encodes the run config: judge_r{rise}_f{fall}_sc{sc}. This is what
makes ablations cheap — every distinct (judge, rise, fall, sc) lands in its
own file so trials can be added one at a time.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, raf


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", type=str, required=True,
                        help="Comma-separated seeds, e.g. 0,1,2,3,4")
    parser.add_argument("--judge", type=str, default=config.DEFAULT_JUDGE)
    parser.add_argument("--rise", type=float, default=config.RISE_THRESH)
    parser.add_argument("--fall", type=float, default=config.FALL_THRESH,
                        help="end_freq must be <= fall * max_freq.")
    parser.add_argument("--max-sign-changes", type=int,
                        default=config.MAX_SIGN_CHANGES)
    parser.add_argument("--exclude-windows", type=str,
                        default=",".join(str(y) for y in config.EXCLUDE_WINDOW_YEARS),
                        help="Comma-separated window-start years to drop from the table.")


def _config_tag(judge: str, rise: float, fall: float, sc: int) -> str:
    safe_judge = judge.replace("/", "_")
    return f"{safe_judge}_r{rise:g}_f{fall:g}_sc{sc}"


def _per_trial_paths(tag: str, seed: int) -> tuple[Path, Path]:
    base = config.TABLES_DIR / "per_trial"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{tag}_seed{seed}.csv", base / f"{tag}_seed{seed}.json"


def run_one_trial(
    seed: int,
    judge: str,
    rise: float,
    fall: float,
    max_sign_changes: int,
    exclude: set[int],
) -> tuple[pd.DataFrame, dict]:
    """Compute per-window metrics for a single (seed, judge, params) trial."""
    classifications = raf.load_classifications(seed, judge)

    rows = []
    word_lists: dict[str, dict] = {}
    for year in config.WINDOW_START_YEARS:
        path = config.DATA_DIR / f"logpmf_seed{seed}_{year}.csv"
        if not path.exists():
            continue
        result = raf.compute_window(
            seed=seed,
            year=year,
            classifications=classifications,
            rise=rise,
            fall=fall,
            max_sign_changes=max_sign_changes,
        )
        if year in exclude:
            continue
        rows.append({
            "window_start_year": year,
            "window": f"{year}-{year + 3}",
            "n_top": result["n_top"],
            "n_style": result["n_style"],
            "n_topic": result["n_topic"],
            "n_raf": result["n_raf"],
            "n_raf_style": result["n_raf_style"],
            "n_raf_nonstyle": result["n_raf_nonstyle"],
        })
        word_lists[str(year)] = {
            "raf_words": result["raf_words"],
            "raf_style_words": result["raf_style_words"],
            "raf_nonstyle_words": result["raf_nonstyle_words"],
            "style_words": result["style_words"],
            "nonraf_style_words": result["nonraf_style_words"],
        }
    return pd.DataFrame(rows), word_lists


def aggregate(per_trial_dfs: list[pd.DataFrame],
              metric_cols: list[str]) -> pd.DataFrame:
    """Stack per-trial DataFrames into mean / sem / n per (window, metric)."""
    if not per_trial_dfs:
        return pd.DataFrame()
    long = pd.concat(per_trial_dfs, ignore_index=True)
    grouped = long.groupby("window_start_year", as_index=False)

    out_rows = []
    for year, g in grouped:
        row = {
            "window_start_year": int(year),
            "window": g["window"].iloc[0],
            "n_trials": int(len(g)),
        }
        for col in metric_cols:
            vals = g[col].astype(float).values
            mean = float(np.mean(vals))
            sem = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
            row[f"{col}_mean"] = mean
            row[f"{col}_sem"] = sem
        out_rows.append(row)

    return pd.DataFrame(out_rows).sort_values("window_start_year").reset_index(drop=True)


def _format_cell(mean: float, sem: float, n: int) -> str:
    if n <= 1:
        return f"{mean:.1f}"
    return f"${mean:.1f} \\pm {2 * sem:.1f}$"


def write_latex(combined: pd.DataFrame, out_path: Path) -> None:
    lines = [
        r"\begin{tabular}{|c|c|c|c|}",
        r"    \hline",
        r"    Window & Style RAF & Non-style RAF & Total style \\",
        r"    \hline",
    ]
    for _, r in combined.iterrows():
        n = int(r["n_trials"])
        total = _format_cell(r["n_style_mean"], r["n_style_sem"], n)
        s = _format_cell(r["n_raf_style_mean"], r["n_raf_style_sem"], n)
        ns = _format_cell(r["n_raf_nonstyle_mean"], r["n_raf_nonstyle_sem"], n)
        lines.append(f"    {r['window']} & {s} & {ns} & {total} \\\\")
    lines.append(r"    \hline")
    lines.append(r"\end{tabular}")
    out_path.write_text("\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    exclude = {int(s) for s in args.exclude_windows.split(",") if s.strip()}
    tag = _config_tag(args.judge, args.rise, args.fall, args.max_sign_changes)

    per_trial_dfs: list[pd.DataFrame] = []
    for seed in seeds:
        try:
            df, word_lists = run_one_trial(
                seed, args.judge, args.rise, args.fall,
                args.max_sign_changes, exclude,
            )
        except FileNotFoundError as e:
            print(f"Seed {seed}: SKIP — {e}")
            continue

        csv_path, json_path = _per_trial_paths(tag, seed)
        df.to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(word_lists, indent=2, sort_keys=True))
        per_trial_dfs.append(df.assign(seed=seed))
        print(f"  seed={seed}: wrote {csv_path}")

    if not per_trial_dfs:
        print("No trials produced — nothing to aggregate.")
        return

    metric_cols = ["n_style", "n_topic", "n_raf", "n_raf_style", "n_raf_nonstyle"]
    combined = aggregate(per_trial_dfs, metric_cols)
    combined_csv = config.TABLES_DIR / f"{tag}_combined.csv"
    combined.to_csv(combined_csv, index=False)
    print(f"\nCombined table → {combined_csv}")

    tex_path = config.TABLES_DIR / f"{tag}_combined.tex"
    write_latex(combined, tex_path)
    print(f"LaTeX table     → {tex_path}\n")

    with open(tex_path) as f:
        print(f.read())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_args(p)
    run(p.parse_args())
