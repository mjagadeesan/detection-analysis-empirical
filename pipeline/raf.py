"""Rise-and-fall computation, shared by analysis and plot steps.

Pure functions over per-window logpmf CSVs + classifications JSON. Decouples
the metric definition from the table/plot code so ablations on rise/fall/sc
thresholds and judge are just different arguments here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def freq_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("freq_pm_")]


def quarter_labels(df: pd.DataFrame) -> list[str]:
    return [c.removeprefix("freq_pm_") for c in freq_columns(df)]


def load_window(seed: int, year: int) -> pd.DataFrame:
    return pd.read_csv(config.DATA_DIR / f"logpmf_seed{seed}_{year}.csv")


def load_classifications(seed: int, judge: str) -> dict[str, str]:
    safe = judge.replace("/", "_")
    p = config.CLS_DIR / f"seed{seed}_{safe}.json"
    if not p.exists():
        raise FileNotFoundError(f"No classifications at {p}")
    return json.loads(p.read_text())


def rise_and_fall_mask(
    freqs: np.ndarray,
    rise: float,
    fall: float,
    max_sign_changes: int,
) -> np.ndarray:
    """Mask of words satisfying the rise-and-fall criterion:
    max >= rise*initial, end <= fall*max, and 1 <= sign_changes <= max_sign_changes.
    """
    initial = freqs[:, 0]
    max_freq = freqs.max(axis=1)
    end_freq = freqs[:, -1]

    rise_ok = max_freq >= rise * initial
    fall_ok = end_freq <= fall * max_freq

    diffs = np.diff(freqs, axis=1)
    signs = np.sign(diffs)
    sign_changes = np.sum(np.abs(np.diff(signs, axis=1)) > 0, axis=1)
    single_peaked = (sign_changes >= 1) & (sign_changes <= max_sign_changes)

    return rise_ok & fall_ok & single_peaked


def compute_window(
    seed: int,
    year: int,
    classifications: dict[str, str],
    rise: float,
    fall: float,
    max_sign_changes: int,
    top_n: int = config.TOP_N_WORDS,
) -> dict:
    """Compute rise-and-fall metrics for one (seed, window-year)."""
    df = load_window(seed, year).head(top_n).copy()
    freq_cols = freq_columns(df)
    freqs = df[freq_cols].values

    raf_mask = rise_and_fall_mask(freqs, rise, fall, max_sign_changes)

    labels = np.array([classifications.get(w, "unknown") for w in df["word"]])
    style_mask = labels == "style"
    topic_mask = labels == "topic"

    raf_words = df["word"][raf_mask].tolist()
    raf_style_words = df["word"][raf_mask & style_mask].tolist()
    raf_nonstyle_words = df["word"][raf_mask & ~style_mask].tolist()
    style_words = df["word"][style_mask].tolist()
    nonstyle_words = df["word"][~style_mask].tolist()
    nonraf_style_words = df["word"][style_mask & ~raf_mask].tolist()

    return {
        "year": year,
        "quarters": quarter_labels(df),
        "n_top": int(len(df)),
        "n_style": int(style_mask.sum()),
        "n_topic": int(topic_mask.sum()),
        "n_raf": int(raf_mask.sum()),
        "n_raf_style": int((raf_mask & style_mask).sum()),
        "n_raf_nonstyle": int((raf_mask & ~style_mask).sum()),
        "raf_words": raf_words,
        "raf_style_words": raf_style_words,
        "raf_nonstyle_words": raf_nonstyle_words,
        "style_words": style_words,
        "nonstyle_words": nonstyle_words,
        "nonraf_style_words": nonraf_style_words,
    }
