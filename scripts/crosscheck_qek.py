"""Check the kernel and the shot histograms against Pasqal's open-source libraries.

Needs quantum-evolution-kernel, which brings Pulser. From the repository root:

    uv run --no-project --python 3.12 --with quantum-evolution-kernel python scripts/crosscheck_qek.py

It downloads the PTC_FM sample shipped with the library (279 graphs: a Pulser sequence and 1,000
shots each) and does two things:

1. compares the Gram matrix of qek.kernel.FastQEK with the one built by rydkernel, with the whole
   excitation histogram and with the bin where every atom is excited emptied, as the library does;
2. re-simulates the sequences of up to 8 atoms with Pulser's QutipEmulator and compares the
   excitation histogram of the shipped shots with the emulated one, against the distance that
   1,000 shots of the emulated distribution would show by chance.
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pulser_simulation import QutipEmulator  # noqa: E402
from qek.data.processed_data import load_dataset  # noqa: E402
from qek.kernel import FastQEK  # noqa: E402

from rydkernel.archives import excitation_histogram  # noqa: E402
from rydkernel.fetch import open_url  # noqa: E402
from rydkernel.kernels import exp_gram, js_divergence, library_histograms  # noqa: E402

SAMPLE_URL = (
    "https://raw.githubusercontent.com/pasqal-io/quantum-evolution-kernel/"
    "main/examples/ptcfm_processed_dataset.json"
)
SAMPLE_BYTES = 2641670
KERNEL_SAMPLES = 100
MAX_ATOMS = 8
EMULATED_SHOTS = 20000
NULL_DRAWS = 200
SHIPPED_SHOTS = 1000


def download(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open_url(SAMPLE_URL) as source:
            path.write_bytes(source.read())
    if path.stat().st_size != SAMPLE_BYTES:
        raise RuntimeError(f"{path} is not the {SAMPLE_BYTES}-byte sample shipped with the library")


def padded_histograms(state_dicts: list[dict[str, int]]) -> np.ndarray:
    sizes = [len(next(iter(d))) for d in state_dicts]
    hist = np.zeros((len(state_dicts), max(sizes) + 1))
    for row, (counts, n) in enumerate(zip(state_dicts, sizes, strict=True)):
        hist[row, : n + 1] = excitation_histogram(counts, n)
    return hist


def kernel_check(data) -> dict:
    subset = data[:KERNEL_SAMPLES]
    sizes = np.array([len(next(iter(item.state_dict))) for item in subset])
    hist = padded_histograms([item.state_dict for item in subset])
    conventions = {
        "whole_histogram": hist,
        "all_excited_bin_emptied": library_histograms(hist[:, None, :], sizes)[:, 0],
    }
    full_bin = hist[np.arange(len(sizes)), sizes]
    result = {
        "samples": len(subset),
        "share_of_shots_with_every_atom_excited": {
            "mean": float(full_bin.mean()),
            "max": float(full_bin.max()),
            "graphs_with_some": int((full_bin > 0).sum()),
        },
        "max_abs_difference_to_FastQEK": {name: {} for name in conventions},
    }
    for mu in (1.0, 10.0, 100.0):
        library = FastQEK(mu=mu)(subset)
        for name, h in conventions.items():
            gram = exp_gram(js_divergence(h, h), mu)
            result["max_abs_difference_to_FastQEK"][name][str(mu)] = float(
                np.abs(library - gram).max()
            )
    return result


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def emulation_check(data) -> dict:
    rng = np.random.default_rng(0)
    np.random.seed(0)  # Pulser draws its shots from numpy's global generator
    rows = []
    for index, item in enumerate(data):
        n = len(next(iter(item.state_dict)))
        if n > MAX_ATOMS:
            continue
        emulator = QutipEmulator.from_sequence(item._sequence)
        counts = emulator.run().sample_final_state(N_samples=EMULATED_SHOTS)
        emulated = excitation_histogram(dict(counts), n)
        shipped = excitation_histogram(item.state_dict, n)
        null = [
            total_variation(emulated, rng.multinomial(SHIPPED_SHOTS, emulated) / SHIPPED_SHOTS)
            for _ in range(NULL_DRAWS)
        ]
        rows.append(
            {
                "index": index,
                "atoms": n,
                "distance": total_variation(emulated, shipped),
                "chance_95th_percentile": float(np.percentile(null, 95)),
            }
        )
    within = [r["distance"] <= r["chance_95th_percentile"] for r in rows]
    return {
        "sequences": len(rows),
        "within_chance": int(sum(within)),
        "median_distance": float(np.median([r["distance"] for r in rows])),
        "median_chance_95th_percentile": float(
            np.median([r["chance_95th_percentile"] for r in rows])
        ),
        "largest_distance": max(rows, key=lambda r: r["distance"]),
    }


def main() -> None:
    path = ROOT / "work" / "qek" / "ptcfm_processed_dataset.json"
    download(path)
    data = load_dataset(str(path))
    report = {
        "versions": {
            name: version(name)
            for name in ("quantum-evolution-kernel", "pulser", "pulser-simulation")
        },
        "sample_size": len(data),
        "kernel": kernel_check(data),
        "emulation": emulation_check(data),
    }
    out = ROOT / "results" / "crosscheck_qek.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
