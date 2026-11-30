"""Summaries, hypothesis verdicts and README tables rebuilt from the stored outcomes."""

from __future__ import annotations

import numpy as np

from rydkernel.protocol import Outcome
from rydkernel.stats import (
    accuracy_interval,
    auc,
    balanced_accuracy,
    paired_difference,
    per_graph_accuracy,
)
from rydkernel.study import SHUFFLED, labels_for

CLASSICAL = ("size", "degree", "wl", "wl_labeled", "hardcore", "hardcore_pooled", "gin")
CONTRASTS = (
    ("C1", "qek_1us_global", "wl"),
    ("C2", "qek_1us_local", "wl_labeled"),
    ("C3", "qek_1us_global_pooled", "qek_1us_global"),
    ("C4", "qek_1us_local_pooled", "qek_1us_local"),
    ("C5", "qek_1us_global", "size"),
    ("C6", "qek_1us_global", "hardcore"),
    ("C7", "qek_1us_global_pooled", "hardcore_pooled"),
    ("C8", "qek_1us_global_pooled", "best_classical"),
    ("C9", "qek_1us_local_pooled", "best_classical"),
)
EXPLORATORY = (
    ("E1", "qek_2us_global", "wl"),
    ("E2", "qek_2us_local", "wl_labeled"),
    ("E3", "qek_2us_global", "size"),
    ("E4", "qek_1us_global_library", "qek_1us_global"),
)
MARKERS = ("<!-- results:start -->", "<!-- results:end -->")


def summarize(y: np.ndarray, outcomes: dict[str, Outcome], n_boot: int = 2000) -> dict:
    majority_rate = float(np.bincount(y).max() / len(y))
    methods, per_graph = {}, {}
    for name, out in outcomes.items():
        labels = labels_for(name, y)
        per_graph[name] = per_graph_accuracy(out.correct)
        mean, low, high = accuracy_interval(per_graph[name], n_boot=n_boot)
        by_repeat = out.correct.mean(axis=1)
        methods[name] = {
            "accuracy": mean,
            "low": low,
            "high": high,
            "balanced": balanced_accuracy(per_graph[name], labels),
            "auc": None if name.startswith("majority") else auc(out.score, labels),
            "sd_repeats": float(by_repeat.std(ddof=1)) if len(by_repeat) > 1 else 0.0,
        }
        if "majority" in outcomes and name != "majority" and not name.endswith(SHUFFLED):
            paired = paired_difference(per_graph[name], per_graph["majority"], n_boot=n_boot)
            methods[name]["vs_majority"] = {k: paired[k] for k in ("diff", "low", "high")}
    classical = [m for m in CLASSICAL if m in methods]
    best = max(classical, key=lambda m: methods[m]["accuracy"]) if classical else None

    def contrast_set(specs):
        found = {}
        for label, a, b in specs:
            b = best if b == "best_classical" else b
            if a in per_graph and b in per_graph:
                paired = paired_difference(per_graph[a], per_graph[b], n_boot=n_boot)
                found[label] = {"a": a, "b": b, **paired}
        return found

    return {
        "n": int(len(y)),
        "majority_rate": majority_rate,
        "best_classical": best,
        "methods": methods,
        "contrasts": contrast_set(CONTRASTS),
        "exploratory": contrast_set(EXPLORATORY),
    }


def verdicts(summaries: dict[str, dict]) -> dict[str, dict]:
    """Apply the thresholds committed in the README to the summaries of all datasets."""

    def diff(summary, label):
        return summary["contrasts"][label]["diff"]

    def all_datasets(test):
        return "supported" if all(test(s) for s in summaries.values()) else "contradicted"

    def shuffled_gap(summary):
        rate = summary["majority_rate"]
        found = [m["accuracy"] for n, m in summary["methods"].items() if n.endswith(SHUFFLED)]
        return max(abs(a - rate) for a in found)

    h2 = any(
        summary["contrasts"][label]["low"] > 0
        for summary in summaries.values()
        for label in ("C8", "C9")
    )
    return {
        "H1": {"status": all_datasets(lambda s: abs(diff(s, "C1")) < 0.03)},
        "H2": {"status": "supported" if h2 else "contradicted"},
        "H3": {"status": all_datasets(lambda s: abs(diff(s, "C5")) < 0.05)},
        "H4": {
            "status": all_datasets(
                lambda s: abs(diff(s, "C6")) < 0.02 and abs(diff(s, "C7")) < 0.02
            )
        },
        "H5": {"status": all_datasets(lambda s: shuffled_gap(s) < 0.04)},
        "H6": {"status": all_datasets(lambda s: s["contrasts"]["C1"]["min_detectable"] > 0.04)},
    }


def percent(x: float) -> str:
    return f"{100 * x:.1f}"


def points(x: float) -> str:
    return f"{100 * x:+.1f}"


def method_table(summary: dict) -> list[str]:
    lines = [
        "| method | accuracy % [95% interval] | minus majority, points [95% interval] "
        "| balanced accuracy % | AUC | sd over repeats |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in summary["methods"].items():
        auc_text = "n/a" if m["auc"] is None else f"{m['auc']:.3f}"
        v = m.get("vs_majority")
        gap = (
            "n/a" if v is None else f"{points(v['diff'])} [{points(v['low'])}, {points(v['high'])}]"
        )
        lines.append(
            f"| {name} | {percent(m['accuracy'])} [{percent(m['low'])}, {percent(m['high'])}] "
            f"| {gap} | {percent(m['balanced'])} | {auc_text} | {percent(m['sd_repeats'])} |"
        )
    return lines


def contrast_table(summary: dict, key: str = "contrasts") -> list[str]:
    lines = [
        "| contrast | first minus second, points [95% interval] | smallest gap at 80% power |",
        "|---|---|---|",
    ]
    for label, c in summary[key].items():
        lines.append(
            f"| {label}: {c['a']} minus {c['b']} | {points(c['diff'])} "
            f"[{points(c['low'])}, {points(c['high'])}] | {percent(c['min_detectable'])} |"
        )
    return lines


def markdown(summaries: dict[str, dict], checks: dict[str, dict]) -> str:
    lines = []
    for name, summary in summaries.items():
        rate = percent(summary["majority_rate"])
        lines += [
            f"### {name}: {summary['n']} graphs, majority class {rate}%",
            "",
            *method_table(summary),
            "",
            *contrast_table(summary),
            "",
        ]
        if summary.get("exploratory"):
            lines += [
                "Exploratory contrasts, added after the results were seen:",
                "",
                *contrast_table(summary, "exploratory"),
                "",
            ]
    lines += ["### Hypotheses", "", "| | status |", "|---|---|"]
    lines += [f"| {key} | {value['status']} |" for key, value in checks.items()]
    return "\n".join(lines) + "\n"


def fill_markers(text: str, block: str) -> str:
    start, end = MARKERS
    if start not in text or end not in text:
        raise ValueError("the README has no results markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n\n{block}\n{end}{tail}"
