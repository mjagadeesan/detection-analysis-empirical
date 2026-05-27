"""Sample arXiv papers, compute quarterly word frequencies and per-window log-PMF.

Writes one CSV per (seed, window-start-year):
    data/logpmf_seed{seed}_{year}.csv

Each CSV has columns: rank, word, logpmf, freq_pm_<quarter1>, freq_pm_<quarter2>, ...
matching the format produced by the original notebook.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from scipy import stats
from tqdm import tqdm

from . import config


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-path", type=str, default=str(config.DATA_PATH))
    parser.add_argument("--force", action="store_true",
                        help="Re-sample even if output CSVs exist.")


def _load_filtered_papers(data_path: str) -> pd.DataFrame:
    """Load arXiv metadata, filter to CS within date range. Cache to parquet.

    The raw JSON is large — caching the filtered slice means subsequent seeds
    don't re-parse the file.
    """
    cache_path = config.DATA_DIR / "filtered_papers.parquet"
    if cache_path.exists():
        print(f"Loading filtered papers from cache: {cache_path}")
        return pd.read_parquet(cache_path)

    start_ts = pd.to_datetime(config.START_DATE)
    end_ts = pd.to_datetime(config.END_DATE)
    use_cols = ["id", "title", "abstract", "categories", "update_date"]

    parts = []
    for chunk in tqdm(pd.read_json(data_path, lines=True, chunksize=100_000),
                      desc="Loading arXiv"):
        c = chunk[use_cols].copy()
        # Force string dtype on text columns: arXiv IDs like "2512.17007" parse
        # as floats in some chunks, breaking parquet's type inference downstream.
        for col in ("id", "title", "abstract", "categories"):
            c[col] = c[col].astype("string")
        c["primary_cat"] = c["categories"].str.split().str[0]
        c["published"] = pd.to_datetime(
            c["update_date"], errors="coerce", utc=True
        ).dt.tz_convert(None)
        c = c.dropna(subset=["published"])
        c = c[(c["published"] >= start_ts) & (c["published"] <= end_ts)]
        c = c[c["primary_cat"].str.startswith(f"{config.CATEGORY}.")]
        if not c.empty:
            parts.append(c[["id", "title", "abstract", "primary_cat", "published"]])

    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    print(f"Cached {len(df):,} filtered papers to {cache_path}")
    return df


def _monthly_sample(df: pd.DataFrame, n_per_month: int, seed: int) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["month"] = df["published"].dt.to_period("M")
    sampled = (
        df.groupby("month", group_keys=False)
        .apply(lambda g: g.sample(n=min(n_per_month, len(g)), random_state=seed))
        .reset_index(drop=True)
    )
    return sampled.drop(columns=["month"], errors="ignore")


def _preprocess(text: str, stop_words: set[str]) -> list[str]:
    if pd.isna(text):
        return []
    text = text.lower()
    tokens = word_tokenize(text)
    return [t for t in tokens if t.isalpha() and len(t) >= 3 and t not in stop_words]


def _compute_quarterly_freqs(df_papers: pd.DataFrame) -> tuple[dict, list[str]]:
    """Tokenize abstracts, group by quarter, return (freqs_per_quarter, vocabulary)."""
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    stop_words = set(stopwords.words("english"))

    quarterly_freqs: dict[str, Counter] = defaultdict(Counter)
    df_papers = df_papers.copy()
    df_papers["quarter"] = pd.PeriodIndex(df_papers["published"], freq="Q")

    for quarter, group in tqdm(df_papers.groupby("quarter"),
                               desc="Tokenizing quarters"):
        for abstract in group["abstract"]:
            quarterly_freqs[str(quarter)].update(_preprocess(abstract, stop_words))

    all_words: Counter = Counter()
    for qc in quarterly_freqs.values():
        all_words.update(qc)
    vocabulary = [w for w, _ in all_words.most_common(config.VOCAB_SIZE)]
    return quarterly_freqs, vocabulary


def _build_arrays(quarterly_freqs: dict, vocabulary: list[str]):
    quarters_sorted = sorted(quarterly_freqs.keys(),
                             key=lambda q: pd.Period(q).to_timestamp())
    word_to_idx = {w: i for i, w in enumerate(vocabulary)}
    n_words = len(vocabulary)
    n_quarters = len(quarters_sorted)

    word_counts = np.zeros((n_words, n_quarters), dtype=np.int64)
    total_words_arr = np.zeros(n_quarters, dtype=np.int64)
    for q_idx, q in enumerate(quarters_sorted):
        wc = quarterly_freqs[q]
        total_words_arr[q_idx] = sum(wc.values())
        for w, c in wc.items():
            i = word_to_idx.get(w)
            if i is not None:
                word_counts[i, q_idx] = c

    return quarters_sorted, word_counts, total_words_arr


def _compute_window(start_idx: int, n_quarters: int, word_counts, total_words_arr):
    """Return (logpmf, window_indices) for a window starting at start_idx, or None."""
    window_indices = list(range(start_idx, min(start_idx + 12, n_quarters)))
    if len(window_indices) < 8:
        return None

    prior_start = max(0, start_idx - config.PRIOR_QUARTERS)
    prior_end = start_idx
    prior_counts = word_counts[:, prior_start:prior_end].sum(axis=1)
    prior_total = int(total_words_arr[prior_start:prior_end].sum())
    if prior_total == 0:
        return None

    p = prior_counts / prior_total
    p = np.clip(p, 1e-15, 1.0 - 1e-15)

    year2_indices = window_indices[4:8]
    if len(year2_indices) < 4:
        return None

    y2_start, y2_end = year2_indices[0], year2_indices[-1] + 1
    year2_counts = word_counts[:, y2_start:y2_end].sum(axis=1)
    year2_total = int(total_words_arr[y2_start:y2_end].sum())
    if year2_total == 0:
        return None

    logpmf = stats.binom.logpmf(year2_counts, year2_total, p)
    logpmf = np.where(np.isfinite(logpmf), logpmf, -1e10)
    return logpmf, window_indices


def _write_window_csv(out_path, logpmf, vocabulary, window_indices,
                      quarters_sorted, word_counts, total_words_arr):
    quarters = [quarters_sorted[i] for i in window_indices]
    data = {"word": vocabulary, "logpmf": logpmf}
    for q_idx, q_label in zip(window_indices, quarters):
        tw = total_words_arr[q_idx]
        if tw > 0:
            data[f"freq_pm_{q_label}"] = word_counts[:, q_idx] / tw * 1e6
        else:
            data[f"freq_pm_{q_label}"] = np.zeros(len(vocabulary))
    df = pd.DataFrame(data).sort_values("logpmf").reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    df.to_csv(out_path, index=False)


def run(args: argparse.Namespace) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    expected = [
        config.DATA_DIR / f"logpmf_seed{args.seed}_{y}.csv"
        for y in config.WINDOW_START_YEARS
    ]
    if not args.force and all(p.exists() for p in expected):
        print(f"All CSVs for seed={args.seed} exist; use --force to rebuild.")
        return

    df_all = _load_filtered_papers(args.data_path)
    print(f"Filtered papers: {len(df_all):,}")

    df_papers = _monthly_sample(df_all, config.PAPERS_PER_MONTH, args.seed)
    print(f"Seed {args.seed}: sampled {len(df_papers):,} rows")

    quarterly_freqs, vocabulary = _compute_quarterly_freqs(df_papers)
    quarters_sorted, word_counts, total_words_arr = _build_arrays(
        quarterly_freqs, vocabulary
    )
    quarter_to_idx = {q: i for i, q in enumerate(quarters_sorted)}
    n_quarters = len(quarters_sorted)

    for start_year in config.WINDOW_START_YEARS:
        q_label = f"{start_year}Q4"
        if q_label not in quarter_to_idx:
            continue
        result = _compute_window(
            quarter_to_idx[q_label], n_quarters, word_counts, total_words_arr
        )
        if result is None:
            continue
        logpmf, window_indices = result
        out_path = config.DATA_DIR / f"logpmf_seed{args.seed}_{start_year}.csv"
        _write_window_csv(out_path, logpmf, vocabulary, window_indices,
                          quarters_sorted, word_counts, total_words_arr)
        print(f"  wrote {out_path}")

    print(f"Done seed={args.seed}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_args(p)
    run(p.parse_args())
