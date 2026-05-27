# Analysis

## File layout

```
pipeline/
  __main__.py     CLI dispatcher: python -m pipeline <subcommand>
  config.py       defaults (paths, thresholds, judge prompt)
  sample.py       arXiv → tokenize → logpmf CSVs per (seed, year)
  judge.py        LLM-as-judge: classify top-100 words per (seed, judge)
  raf.py          shared rise-and-fall logic
  analysis.py     per-trial + combined mean ± SEM tables (CSV + LaTeX)
  plot_window.py  per-trial RAF / non-RAF style-word frequency plots
  plot_counts.py  per-window count line plot (style/topic × RAF/all)
  wordtable.py    per-trial LaTeX table of word lists by (style, RAF) bucket
```

Outputs live under (created on first run):

```
data/
  filtered_papers.parquet                    arXiv slice cached once
  logpmf_seed{seed}_{year}.csv               per-window log-pmf + per-quarter freqs
classifications/
  seed{seed}_{judge}.json                    {word: "topic"|"style"|"unknown"}
tables/
  per_trial/{tag}_seed{seed}.csv             per-window counts for one trial
  per_trial/{tag}_seed{seed}.json            cached RAF word lists per window
  {tag}_combined.csv                         mean / sem / n per metric
  {tag}_combined.tex                         LaTeX table (mean ± SEM)
  {tag}_seed{seed}_words.tex                 per-window word lists by bucket (one trial)
plots/
  {tag}_year{year}_seed{seed}_raf_style.png
  {tag}_year{year}_seed{seed}_nonraf_style.png
  {tag}_year{year}_seed{seed}_words.txt
  {tag}_counts.png                           per-window counts (4 lines)
```

`tag = {judge}_r{rise}_f{fall}_sc{sc}` — every distinct config writes to its
own files, so prior runs are never clobbered and ablations stack alongside
the baseline.

## Setup

Required: `arxiv-metadata-oai-snapshot.json` in the project root, plus the
packages already used by the notebook (`pandas`, `numpy`, `scipy`, `nltk`,
`tqdm`, `matplotlib`, `openai`, `pyarrow`).

### Dataset download

`arxiv-metadata-oai-snapshot.json` should be downloaded from https://www.kaggle.com/datasets/Cornell-University/arxiv

### Judge setup

```bash
export OPENAI_API_KEY=sk-...
```

## Basic 5-trial run (default thresholds, default judge)

```bash
for s in 0 1 2 3 4; do python -m pipeline sample --seed $s; done
for s in 0 1 2 3 4; do python -m pipeline judge  --seed $s; done   # judge defaults to gpt-5.4-mini
python -m pipeline analyze     --seeds 0,1,2,3,4
python -m pipeline plot-counts
```

`plot-counts` produces the main figure: four lines across windows — Style
(RTF), Topic (RTF), Style (all), Topic (all) — reading
`tables/{tag}_combined.csv` and drawing error bars (±SEM) across the 5
trials. Output: `plots/{tag}_counts.png`.

Defaults (set in `config.py`): judge `gpt-5.4-mini`, rise `1.5`, fall `0.95`,
max sign changes `4`, top-N `100`, papers/month `3000`.
The `2023` window is excluded from tables by default (incomplete data).

## Ablations

All ablations use the same 5 seeds as the baseline.

```bash
# Judge ablation (swap to nano)
for s in 0 1 2 3 4; do python -m pipeline judge --seed $s --judge gpt-5-nano-2025-08-07; done
python -m pipeline analyze     --seeds 0,1,2,3,4 --judge gpt-5-nano-2025-08-07
python -m pipeline plot-counts --judge gpt-5-nano-2025-08-07

# Rise threshold
python -m pipeline analyze     --seeds 0,1,2,3,4 --rise 1.1
python -m pipeline plot-counts --rise 1.1

# Fall threshold
python -m pipeline analyze     --seeds 0,1,2,3,4 --fall 0.8
python -m pipeline plot-counts --fall 0.8

# Max sign changes
python -m pipeline analyze     --seeds 0,1,2,3,4 --max-sign-changes 2
python -m pipeline plot-counts --max-sign-changes 2
```

Per-window plots for an ablation run:

```bash
python -m pipeline plot --seeds 0,1,2,3,4 --rise 1.3 --year 2022
```

## Subcommand reference

### `sample`
Loads `arxiv-metadata-oai-snapshot.json` (cached after first run as
`data/filtered_papers.parquet`), draws a per-month sample for the given
`--seed`, tokenizes abstracts, and writes one log-pmf CSV per window-start
year. Idempotent unless `--force` is passed.

### `judge`
Reads all `data/logpmf_seed{seed}_*.csv` files, takes the union of top-N
words across windows, and classifies each unique word once via the
specified `--judge` model. Writes incrementally to
`classifications/seed{seed}_{judge}.json` so an interrupt does not lose
progress. Existing labels are reused unless `--force` is passed.

### `analyze`
For each `--seeds` × the given `(judge, rise, fall, max_sign_changes)`,
computes per-window rise-and-fall counts split by style / non-style. Writes
per-trial CSV + JSON, then aggregates across seeds into a combined mean ±
SEM table (CSV and LaTeX). Prints the LaTeX table to stdout.

Aggregation: SEM = std / √n with `ddof=1`; cells in single-trial runs
print as plain means.

### `plot`
For the target window-year (default `2022`) and each provided seed,
reads the cached RAF word lists from `analyze` and the per-quarter freqs
from `data/`, and writes:
- `*_raf_style.png` — rise-and-fall style words, normalized to initial = 1.0
- `*_nonraf_style.png` — style words that did **not** rise-and-fall
- `*_words.txt` — sorted word lists for both groups

`analyze` must have been run for the same `(judge, rise, fall, sc)` config
first, since `plot` reads its cached JSON.

### `plot-counts`
Reads `tables/{tag}_combined.csv` and draws four lines across windows:
Style (RTF), Topic (RTF), Style (all), Topic (all). Error bars (±SEM) are
shown when more than one trial was aggregated. Output:
`plots/{tag}_counts.png`. Run `analyze` first.

```bash
python -m pipeline plot-counts
```

### `wordtable`
For one `--seed`, writes a LaTeX table with one row per window and columns
for the (style, RAF) buckets of the top-N: RAF style, RAF non-style,
Non-RAF style. Pass `--include-nonraf-nonstyle` to add the (large) fourth
column. Output: `tables/{tag}_seed{seed}_words.tex` (also printed).

```bash
# Per-trial word list table for seed 2 (defaults: gpt-5.4-mini, r1.5, f0.95, sc4)
python -m pipeline wordtable --seed 2
```

## Caching notes

- Filtered arXiv papers cached to parquet — sampling 5 seeds re-tokenizes but
  doesn't re-parse the JSON.
- Classifications saved after every word — safe to interrupt and resume.
- RAF word lists cached per trial — `plot` is fast (no re-analysis).
- Re-runs are idempotent: `sample` and `judge` skip when outputs exist;
  `analyze` overwrites its own tag's outputs only.

## Notes on the rise-and-fall criterion

`raf.rise_and_fall_mask` requires three conditions on the 12-quarter
normalized frequency curve:
- `max_freq ≥ rise × initial` (default rise = 1.5: at least 50% above start)
- `end_freq ≤ fall × max_freq` (default fall = 0.95: end at least 5% below peak)
- `1 ≤ sign_changes ≤ max_sign_changes` (default 4): single-peaked-ish shape

`fall < 1.0` implies the peak is strictly before the final quarter.
