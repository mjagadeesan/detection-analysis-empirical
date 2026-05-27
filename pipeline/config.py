from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "arxiv-metadata-oai-snapshot.json"
DATA_DIR = ROOT / "data"
CLS_DIR = ROOT / "classifications"
TABLES_DIR = ROOT / "tables"
PLOTS_DIR = ROOT / "plots"

CATEGORY = "cs"
START_DATE = "2013-01-01"
END_DATE = "2025-12-31"
PAPERS_PER_MONTH = 3000

VOCAB_SIZE = 10_000
TOP_N_WORDS = 100
PRIOR_QUARTERS = 4

WINDOW_START_YEARS = list(range(2014, 2026))
EXCLUDE_WINDOW_YEARS = {2023}

RISE_THRESH = 1.5
FALL_THRESH = 0.95
MAX_SIGN_CHANGES = 4

DEFAULT_JUDGE = "gpt-5.4-mini"
ABLATION_JUDGE = "gpt-5-nano-2025-08-07"

TARGET_PLOT_YEAR = 2022

JUDGE_SYSTEM_PROMPT = """You are an expert linguist analyzing word frequency changes in academic computer science papers (arXiv CS abstracts).

A word's usage frequency changed significantly over a time period. Classify it as either:

- "topic": The frequency change is primarily because the word relates to a research topic, method, dataset, tool, technology, or domain-specific concept that became more or less popular (e.g., "transformer", "bert", "diffusion", "covid", "blockchain", "federated", "adversarial", "pruning").

- "style": The frequency change primarily reflects a change in writing style, rhetoric, word choice, or language patterns not tied to a specific research topic (e.g., "delve", "comprehensive", "notably", "leveraging", "crucial", "showcasing", "underscores", "innovative").

Respond with ONLY "topic" or "style". No other text."""
