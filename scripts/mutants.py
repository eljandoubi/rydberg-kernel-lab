"""Apply hand-made faults one at a time to a temporary copy of the code; list those the tests miss.

Usage: python scripts/mutants.py [--only SUBSTRING] [--write FILE]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# fmt: off
FAULTS = [
    ("graphs.py", 'for a, b in zip(sources, targets, strict=True) if a != b}', 'for a, b in zip(sources, targets, strict=True)}', "self-loops kept"),
    ("graphs.py", "(min(a, b), max(a, b))", "(a, b)", "both directions of an edge kept"),
    ("graphs.py", "max(range(len(row)), key=row.__getitem__)", "min(range(len(row)), key=row.__getitem__)", "atom type taken from the smallest entry"),
    ("archives.py", 'hist[bits.count("1")] += count', 'hist[bits.count("0")] += count', "ground-state atoms counted instead of excited ones"),
    ("archives.py", "return hist / hist.sum()", "return hist", "histogram not normalised"),
    ("archives.py", 'sorted(doc["bitstrings"], key=int)', 'sorted(doc["bitstrings"])', "times sorted as text"),
    ("archives.py", "if len(bits) != n:", "if len(bits) > n:", "short bitstrings accepted"),
    ("archives.py", "return sorted(records, key=lambda record: record.graph.idx)", "return records", "graphs left in archive order"),
    ("dataset.py", "elif found != graphs:", "elif False:", "archives with other graphs accepted"),
    ("dataset.py", "if any(r.times != times for r in records):", "if False:", "different time grids accepted"),
    ("kernels.py", "mixture = 0.5 * (a[:, None, :] + b[None, :, :])", "mixture = a[:, None, :] + b[None, :, :]", "mixture not halved"),
    ("kernels.py", "- 0.5 * (entropy(a)[:, None] + entropy(b)[None, :])", "- (entropy(a)[:, None] + entropy(b)[None, :])", "entropies not halved"),
    ("kernels.py", "return np.exp(-mu * divergence)", "return np.exp(mu * divergence)", "kernel grows with the divergence"),
    ("kernels.py", "return np.mean([exp_gram(d, mu) for d in divergences], axis=0)", "return np.sum([exp_gram(d, mu) for d in divergences], axis=0)", "pooling sums instead of averaging"),
    ("kernels.py", "return -(p * np.log(safe)).sum(axis=-1)", "return (p * np.log(safe)).sum(axis=-1)", "entropy sign flipped"),
    ("kernels.py", "out[np.arange(len(out)), :, sizes] = 0.0", "out[np.arange(len(out)), :, sizes - 1] = 0.0", "full bin taken one place too low"),
    ("kernels.py", "out[np.arange(len(out)), :, sizes] = 0.0", "out[np.arange(len(out)), :, 0] = 0.0", "ground-state bin emptied instead of the full one"),
    ("kernels.py", "return out / left", "return out", "histogram not rescaled after the bin is emptied"),
    ("kernels.py", "if (left <= 0).any():", "if (left < 0).any():", "histogram with nothing left accepted"),
    ("baselines.py", "[[g.n, len(g.edges)] for g in graphs]", "[[g.n, g.n] for g in graphs]", "edge count replaced by the node count"),
    ("baselines.py", "shares[row, degree] = count / len(found)", "shares[row, degree] = count", "degree counts not turned into shares"),
    ("baselines.py", "list(g.node_labels) if labeled else [0] * g.n", "list(g.node_labels) if not labeled else [0] * g.n", "atom labels used only when asked not to"),
    ("baselines.py", "tuple(sorted(current[u] for u in adjacent[v]))", "tuple(current[u] for u in adjacent[v])", "neighbour colours not sorted"),
    ("baselines.py", "total = total + features @ features.T", "total = features @ features.T", "WL stages not accumulated"),
    ("baselines.py", "scale = np.sqrt(np.diag(total))", "scale = np.diag(total)", "WL kernel normalised with the wrong scale"),
    ("baselines.py", "with_v = (0, *count(nodes - adjacent[v] - {v}))", "with_v = (0, *count(nodes - {v}))", "neighbours of the chosen vertex kept"),
    ("baselines.py", "out[i + j] += x * y", "out[i + j] = x * y", "polynomial product overwrites terms"),
    ("baselines.py", "+ sizes * np.log(fugacity)", "- sizes * np.log(fugacity)", "fugacity inverted"),
    ("baselines.py", "if fugacity <= 0:", "if fugacity < 0:", "zero fugacity accepted"),
    ("protocol.py", "if accuracy > best_accuracy + 1e-12:", "if accuracy >= best_accuracy:", "the last of equal scores wins"),
    ("protocol.py", "random_state=seed * 1000 + repeat", "random_state=seed * 1000", "every repeat uses the same split"),
    ("protocol.py", "np.bincount(y[train]).argmax()", "np.bincount(y[train]).argmin()", "majority baseline predicts the rarer class"),
    ("protocol.py", "StratifiedKFold(folds, shuffle=True, random_state=seed * 1000 + repeat)", "StratifiedKFold(folds, shuffle=False)", "folds not shuffled"),
    ("protocol.py", "model = SVC(C=c, kernel=\"precomputed\").fit(gram[np.ix_(train, train)], y[train])", "model = SVC(C=c, kernel=\"precomputed\").fit(gram[np.ix_(train, train)], y[train][::-1])", "training labels reversed in the outer fit"),
    ("protocol.py", "predicted = model.predict(block[np.ix_(held, fit)])", "predicted = model.predict(block[np.ix_(fit, fit)])[: len(held)]", "inner folds scored on training rows"),
    ("stats.py", "Z_POWER = 0.84", "Z_POWER = 0.0", "power term dropped"),
    ("stats.py", "tail = (1.0 - level) / 2.0 * 100.0", "tail = (1.0 - level) * 100.0", "interval too wide"),
    ("stats.py", "delta = a - b", "delta = b - a", "paired difference reversed"),
    ("stats.py", "if len(np.unique(y)) < 2:", "if len(np.unique(y)) < 1:", "one-class AUC not refused"),
    ("stats.py", "np.mean([per_graph[y == label].mean() for label in np.unique(y)])", "per_graph.mean()", "balanced accuracy is plain accuracy"),
    ("families.py", "scale = x.std(axis=0)", "scale = x.var(axis=0)", "features divided by the variance"),
    ("families.py", "{(g,): np.exp(-g * squared) for g in gammas}", "{(g,): np.exp(g * squared) for g in gammas}", "RBF kernel grows with the distance"),
    ("families.py", "divergence = js_divergence(hist[:, -1], hist[:, -1])", "divergence = js_divergence(hist[:, 0], hist[:, 0])", "first time instead of the last"),
    ("families.py", "hist = hardcore_hist(counts, lam)", "hist = hardcore_hist(counts, 1.0)", "one fugacity used for all"),
    ("families.py", "if (duration, detuning) == LIBRARY_SETTING:", "if False:", "library family never built"),
    ("families.py", "library_histograms(quantum.hist[:, -1:], sizes)", "library_histograms(quantum.hist[:, :1], sizes)", "library family on the first time"),
    ("families.py", "sizes = np.array([g.n for g in graphs])", "sizes = np.array([g.n - 1 for g in graphs])", "atom count off by one"),
    ("report.py", 'abs(diff(s, "C1")) < 0.03', 'abs(diff(s, "C1")) < 0.3', "H1 threshold ten times too loose"),
    ("report.py", 'summary["contrasts"][label]["low"] > 0', 'summary["contrasts"][label]["low"] > -1', "H2 satisfied by any interval"),
    ("report.py", 'max(classical, key=lambda m: methods[m]["accuracy"])', 'min(classical, key=lambda m: methods[m]["accuracy"])', "worst classical method taken as the best"),
    ("report.py", 'return f"{100 * x:.1f}"', 'return f"{100 * x:.2f}"', "percent shown with two decimals"),
    ("report.py", 'return f"{100 * x:+.1f}"', 'return f"{100 * x:.1f}"', "sign of a difference not shown"),
    ("report.py", 'return f"{head}{start}\\n\\n{block}\\n{end}{tail}"', 'return f"{head}{block}{tail}"', "markers removed with the old block"),
    ("report.py", 'float(np.bincount(y).max() / len(y))', 'float(np.bincount(y).min() / len(y))', "majority rate computed on the rarer class"),
    ("study.py", "if name.endswith(SHUFFLED) else y", "if not name.endswith(SHUFFLED) else y", "shuffled labels used for the real runs"),
    ("study.py", "families[name], shuffled, repeats, folds, inner, n_jobs=n_jobs", "families[name], y, repeats, folds, inner, n_jobs=n_jobs", "control scored on the true labels"),
    ("study.py", "merged = {**stored, **new}", "merged = {**new, **stored}", "stored outcomes win over the new run"),
    ("study.py", "return {**plain, **controls}", "return {**controls, **plain}", "shuffled controls listed first"),
    ("study.py", "if any(other.correct.shape != out.correct.shape for other in stored.values()):", "if False:", "other repeats accepted in a merge"),
    ("cli.py", "if args.only and outcomes_path.exists():", "if outcomes_path.exists():", "a full run merges into old outcomes"),
    ("cli.py", "if not np.array_equal(stored_y, data.y):", "if False:", "outcomes of other graphs merged"),
    ("cli.py", "chosen = {**json.loads(chosen_path.read_text(encoding=\"utf-8\")), **chosen}", "chosen = chosen", "stored hyperparameter counts dropped"),
    ("report.py", '("E4", "qek_1us_global_library", "qek_1us_global")', '("E4", "qek_1us_global", "qek_1us_global_library")', "E4 reversed"),
    ("fetch.py", "if not is_valid(path, size, md5):", "if False:", "files never downloaded"),
    ("fetch.py", "and md5_of(path) == md5", "and True", "checksum not compared"),
    ("gin.py", "h = block(h + adj @ h) * mask.unsqueeze(-1)", "h = block(h) * mask.unsqueeze(-1)", "neighbours not aggregated"),
    ("gin.py", "h = block(h + adj @ h) * mask.unsqueeze(-1)", "h = block(h + adj @ h)", "padded nodes not masked"),
]
# fmt: on


def apply(workdir: Path, name: str, old: str, new: str) -> None:
    path = workdir / "src" / "rydkernel" / name
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{name}: expected exactly one match for {old!r}, found {text.count(old)}")
    path.write_text(text.replace(old, new))


def tests_pass(workdir: Path) -> bool:
    env = {**os.environ, "PYTHONPATH": str(workdir / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests"]
    done = subprocess.run(command, cwd=workdir, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="run only the faults whose text contains this")
    parser.add_argument("--write", type=Path, help="write the report to this file")
    args = parser.parse_args()
    faults = [f for f in FAULTS if args.only in " ".join(f)]
    survivors = []
    with tempfile.TemporaryDirectory() as tmp:
        for number, (name, old, new, what) in enumerate(faults, 1):
            workdir = Path(tmp) / f"m{number}"
            shutil.copytree(ROOT / "src", workdir / "src")
            shutil.copytree(ROOT / "tests", workdir / "tests")
            shutil.copy(ROOT / "pyproject.toml", workdir / "pyproject.toml")
            apply(workdir, name, old, new)
            caught = not tests_pass(workdir)
            print(f"{'caught' if caught else 'SURVIVED'}: {name}: {what}", flush=True)
            if not caught:
                survivors.append(f"{name}: {what}")
            shutil.rmtree(workdir)
    lines = [f"{len(faults) - len(survivors)} of {len(faults)} hand-made faults caught"]
    lines += [f"survived: {item}" for item in survivors]
    print("\n".join(lines))
    if args.write:
        args.write.write_text("\n".join(lines) + "\n")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
