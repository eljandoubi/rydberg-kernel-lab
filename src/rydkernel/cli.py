"""Command line: fetch the archives, evaluate every method, rebuild the report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rydkernel.dataset import load_dataset
from rydkernel.fetch import DATASETS, fetch
from rydkernel.report import fill_markers, markdown, summarize, verdicts
from rydkernel.study import (
    chosen_counts,
    load_outcomes,
    merge_outcomes,
    run_dataset,
    save_outcomes,
)


def command_fetch(args: argparse.Namespace) -> int:
    for path in fetch(args.work):
        print(f"{path.name}: ok")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        data = load_dataset(args.work, name)
        outcomes = run_dataset(
            data,
            repeats=args.repeats,
            folds=args.folds,
            n_jobs=args.jobs,
            only=args.only or None,
            gin=not args.no_gin,
            log=print,
        )
        chosen = chosen_counts(outcomes)
        outcomes_path = args.out / f"outcomes_{name}.npz"
        chosen_path = args.out / f"chosen_{name}.json"
        if args.only and outcomes_path.exists():
            stored_y, stored = load_outcomes(outcomes_path)
            if not np.array_equal(stored_y, data.y):
                raise ValueError(f"{outcomes_path} holds the outcomes of other graphs")
            outcomes = merge_outcomes(stored, outcomes)
            if chosen_path.exists():
                chosen = {**json.loads(chosen_path.read_text(encoding="utf-8")), **chosen}
        save_outcomes(outcomes_path, data.y, outcomes)
        chosen_path.write_text(json.dumps(chosen, indent=1, sort_keys=True), encoding="utf-8")
    return 0


def command_report(args: argparse.Namespace) -> int:
    summaries = {}
    for path in sorted(args.results.glob("outcomes_*.npz")):
        y, outcomes = load_outcomes(path)
        summaries[path.stem.removeprefix("outcomes_")] = summarize(y, outcomes)
    try:
        checks = verdicts(summaries)
    except KeyError:
        checks = {}
        print("hypotheses skipped: not every method was run")
    document = {"datasets": summaries, "hypotheses": checks}
    (args.results / "summary.json").write_text(json.dumps(document, indent=1), encoding="utf-8")
    if args.readme:
        text = args.readme.read_text(encoding="utf-8")
        args.readme.write_text(fill_markers(text, markdown(summaries, checks)), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rydkernel", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("fetch", help="download the archives into work/raw")
    sub.add_argument("--work", type=Path, default=Path("work"))
    sub.set_defaults(run=command_fetch)

    sub = commands.add_parser("evaluate", help="run the methods and store per-graph outcomes")
    sub.add_argument("--work", type=Path, default=Path("work"))
    sub.add_argument("--out", type=Path, default=Path("results"))
    sub.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    sub.add_argument("--repeats", type=int, default=5)
    sub.add_argument("--folds", type=int, default=10)
    sub.add_argument("--jobs", type=int, default=1)
    sub.add_argument(
        "--only", nargs="*", help="run only these methods and add them to the stored outcomes"
    )
    sub.add_argument("--no-gin", action="store_true")
    sub.set_defaults(run=command_evaluate)

    sub = commands.add_parser("report", help="rebuild the summary and the README tables")
    sub.add_argument("--results", type=Path, default=Path("results"))
    sub.add_argument("--readme", type=Path, help="README whose results block is rewritten")
    sub.set_defaults(run=command_report)

    args = parser.parse_args(argv)
    return args.run(args)
