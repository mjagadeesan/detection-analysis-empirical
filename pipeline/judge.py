"""LLM-as-judge classifier for top-N words.

For a given (seed, judge model), takes the union of top-N words across all
window CSVs for that seed, classifies each unique word once as
"topic" / "style" / "unknown", and writes:
    classifications/seed{seed}_{judge}.json

The output is {word: label}, shared across all windows for that (seed, judge).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from . import config


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--judge", type=str, default=config.DEFAULT_JUDGE,
                        help="OpenAI model name (e.g. gpt-5-nano-2025-08-07).")
    parser.add_argument("--top-n", type=int, default=config.TOP_N_WORDS)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--force", action="store_true",
                        help="Re-classify even if all words already labeled.")


def _judge_filename(seed: int, judge: str) -> Path:
    safe = judge.replace("/", "_")
    return config.CLS_DIR / f"seed{seed}_{safe}.json"


def _load_existing(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _classify_word(client, model: str, word: str, max_retries: int = 3) -> str:
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                max_completion_tokens=1024,
                messages=[
                    {"role": "system", "content": config.JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": f'Word: "{word}"'},
                ],
            )
            text = response.choices[0].message.content
            if not text:
                raise ValueError(
                    f"empty response (finish_reason="
                    f"{response.choices[0].finish_reason})"
                )
            label = text.strip().lower().strip('"').strip("'")
            if label in ("topic", "style"):
                return label
            raise ValueError(f"unexpected response: {text!r}")
        except Exception as e:
            if attempt < max_retries:
                time.sleep(1)
                continue
            print(f"  failed for {word!r}: {e}")
            return "unknown"


def _collect_top_words(seed: int, top_n: int) -> list[str]:
    """Union of top-N words across all logpmf CSVs for a seed."""
    paths = sorted(config.DATA_DIR.glob(f"logpmf_seed{seed}_*.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No logpmf CSVs for seed={seed}. Run `pipeline sample --seed {seed}` first."
        )
    all_words: set[str] = set()
    for p in paths:
        df = pd.read_csv(p, usecols=["rank", "word"])
        all_words.update(df.head(top_n)["word"].tolist())
    return sorted(all_words)


def run(args: argparse.Namespace) -> None:
    config.CLS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _judge_filename(args.seed, args.judge)

    words = _collect_top_words(args.seed, args.top_n)
    print(f"Seed {args.seed}: {len(words)} unique top-{args.top_n} words across windows")

    existing = {} if args.force else _load_existing(out_path)
    todo = [w for w in words if w not in existing or existing[w] == "unknown"]
    if not todo:
        print(f"All {len(words)} words already classified at {out_path}.")
        return

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(
            f"Set ${args.api_key_env} with your OpenAI API key before running judge."
        )

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    classifications = dict(existing)
    print(f"Classifying {len(todo)} words with {args.judge}...")
    for w in tqdm(todo, desc=f"seed={args.seed} judge={args.judge}"):
        classifications[w] = _classify_word(client, args.judge, w)
        # Incremental save so a crash doesn't lose progress.
        out_path.write_text(json.dumps(classifications, indent=2, sort_keys=True))

    n_topic = sum(1 for v in classifications.values() if v == "topic")
    n_style = sum(1 for v in classifications.values() if v == "style")
    n_unk = sum(1 for v in classifications.values() if v == "unknown")
    print(f"Done. topic={n_topic} style={n_style} unknown={n_unk}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_args(p)
    run(p.parse_args())
