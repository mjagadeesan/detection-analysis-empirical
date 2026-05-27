"""Run baseline + rise / fall / max-sign-changes ablations as one batch.

Each config aggregates across the same `--seeds`. Writes 4 combined tables
(one per config) under `tables/`, with their own `tag` so nothing is
overwritten. The intent is to make ablation runs across all trials a single
command instead of four separate `analyze` invocations.
"""
from __future__ import annotations

import argparse

from . import analysis, config


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--judge", type=str, default=config.DEFAULT_JUDGE)
    parser.add_argument("--rise-ablation", type=float, default=1.3,
                        help="rise threshold for the rise ablation")
    parser.add_argument("--fall-ablation", type=float, default=0.8,
                        help="fall threshold for the fall ablation")
    parser.add_argument("--sc-ablation", type=int, default=2,
                        help="max sign changes for the sc ablation")
    parser.add_argument("--exclude-windows", type=str,
                        default=",".join(str(y) for y in config.EXCLUDE_WINDOW_YEARS))


def run(args: argparse.Namespace) -> None:
    configs = [
        ("baseline",
         config.RISE_THRESH, config.FALL_THRESH, config.MAX_SIGN_CHANGES),
        ("rise",
         args.rise_ablation, config.FALL_THRESH, config.MAX_SIGN_CHANGES),
        ("fall",
         config.RISE_THRESH, args.fall_ablation, config.MAX_SIGN_CHANGES),
        ("max-sign-changes",
         config.RISE_THRESH, config.FALL_THRESH, args.sc_ablation),
    ]

    for name, rise, fall, sc in configs:
        print(f"\n{'=' * 70}")
        print(f"  {name}: rise={rise}, fall={fall}, max_sign_changes={sc}")
        print('=' * 70)
        sub_args = argparse.Namespace(
            seeds=args.seeds,
            judge=args.judge,
            rise=rise,
            fall=fall,
            max_sign_changes=sc,
            exclude_windows=args.exclude_windows,
        )
        analysis.run(sub_args)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_args(p)
    run(p.parse_args())
