"""LaTeX table of per-window word lists, split by (style, RAF) bucket.

For one seed × (judge, rise, fall, sc), writes a 4-column table where each
row is a window and the columns are the four buckets of the top-100:
    RAF style | RAF non-style | Non-RAF style | Non-RAF non-style

Output: tables/{tag}_seed{seed}_words.tex (also printed to stdout).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import analysis, config, raf


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--judge", type=str, default=config.DEFAULT_JUDGE)
    parser.add_argument("--rise", type=float, default=config.RISE_THRESH)
    parser.add_argument("--fall", type=float, default=config.FALL_THRESH)
    parser.add_argument("--max-sign-changes", type=int,
                        default=config.MAX_SIGN_CHANGES)
    parser.add_argument("--exclude-windows", type=str,
                        default=",".join(str(y) for y in config.EXCLUDE_WINDOW_YEARS))
    parser.add_argument("--include-nonraf-nonstyle", action="store_true",
                        help="Include the (often huge) Non-RAF non-style column.")


def _cell(words: list[str]) -> str:
    if not words:
        return r"\emph{(none)}"
    # Sort and escape underscores so LaTeX renders them literally.
    return ", ".join(sorted(words)).replace("_", r"\_")


def _build_word_buckets(seed: int, judge: str, rise: float, fall: float,
                        max_sign_changes: int, exclude: set[int]) -> list[dict]:
    classifications = raf.load_classifications(seed, judge)
    rows = []
    for year in config.WINDOW_START_YEARS:
        if year in exclude:
            continue
        path = config.DATA_DIR / f"logpmf_seed{seed}_{year}.csv"
        if not path.exists():
            continue
        r = raf.compute_window(
            seed=seed, year=year, classifications=classifications,
            rise=rise, fall=fall, max_sign_changes=max_sign_changes,
        )
        # Non-RAF non-style = nonstyle words that didn't pass RAF.
        raf_nonstyle = set(r["raf_nonstyle_words"])
        nonraf_nonstyle = [w for w in r["nonstyle_words"] if w not in raf_nonstyle]
        rows.append({
            "window": f"{year}-{year + 3}",
            "raf_style": r["raf_style_words"],
            "raf_nonstyle": r["raf_nonstyle_words"],
            "nonraf_style": r["nonraf_style_words"],
            "nonraf_nonstyle": nonraf_nonstyle,
        })
    return rows


def write_latex(rows: list[dict], include_nonraf_nonstyle: bool,
                out_path: Path) -> str:
    if include_nonraf_nonstyle:
        cols = ["RAF style", "RAF non-style", "Non-RAF style", "Non-RAF non-style"]
        col_keys = ["raf_style", "raf_nonstyle", "nonraf_style", "nonraf_nonstyle"]
        spec = r"|p{1.4cm}|p{3.5cm}|p{3.5cm}|p{3.5cm}|p{3.5cm}|"
    else:
        cols = ["RAF style", "RAF non-style", "Non-RAF style"]
        col_keys = ["raf_style", "raf_nonstyle", "nonraf_style"]
        spec = r"|p{1.4cm}|p{4.5cm}|p{4.5cm}|p{4.5cm}|"

    header = " & ".join(["Window"] + cols) + r" \\"
    lines = [
        rf"\begin{{tabular}}{{{spec}}}",
        r"    \hline",
        f"    {header}",
        r"    \hline",
    ]
    for r in rows:
        cells = [r["window"]] + [_cell(r[k]) for k in col_keys]
        lines.append("    " + " & ".join(cells) + r" \\")
        lines.append(r"    \hline")
    lines.append(r"\end{tabular}")
    text = "\n".join(lines) + "\n"
    out_path.write_text(text)
    return text


def run(args: argparse.Namespace) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    exclude = {int(s) for s in args.exclude_windows.split(",") if s.strip()}
    tag = analysis._config_tag(args.judge, args.rise, args.fall,
                               args.max_sign_changes)

    rows = _build_word_buckets(args.seed, args.judge, args.rise, args.fall,
                               args.max_sign_changes, exclude)
    if not rows:
        print(f"No window CSVs found for seed={args.seed}.")
        return

    suffix = "_full" if args.include_nonraf_nonstyle else ""
    out_path = (config.TABLES_DIR /
                f"{tag}_seed{args.seed}_words{suffix}.tex")
    text = write_latex(rows, args.include_nonraf_nonstyle, out_path)
    print(f"Wrote {out_path}\n")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_args(p)
    run(p.parse_args())
