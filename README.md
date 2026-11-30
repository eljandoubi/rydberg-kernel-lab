# rydberg-kernel-lab

A paired, repeated cross-validated test of the quantum evolution kernel (QEK) of neutral-atom graph learning against classical graph baselines on MUTAG and PTC_FM. It reads the feature files that the kernel's authors published (Zenodo record 10.5281/zenodo.18016474) and adds the classical methods around them.

The question: how does the QEK compare with classical baselines when every method is scored on the same graphs, with the same splits, nested hyperparameter selection and graph-level paired intervals?

## Hypotheses

Written and committed before any model was scored on MUTAG or PTC_FM. Before this commit I had looked at the file layout, the number of graphs, the label counts, the graph sizes and a few raw shot counts, and had timed the exact independent-set counter on their graphs. The thresholds below are applied by `rydkernel report`, which prints the status of each hypothesis in the results block.

| | hypothesis | counts as supported when |
|---|---|---|
| H1 | The QEK is competitive: the kernel at the last time of the 1 microsecond global-detuning run is as good as the Weisfeiler-Lehman kernel without atom labels. | C1 is within 3 points on both datasets |
| H2 | Pooling over time lets the quantum kernels beat the best classical method of this study (the abstract of the authors' paper makes this claim against its own baselines). | C8 or C9 has an interval above 0 on at least one dataset |
| H3 | The excitation histogram mostly encodes the size of the graph. | C5 is within 5 points on both datasets |
| H4 | A classical hard-core gas on the same graph reproduces the QEK. | C6 and C7 are within 2 points on both datasets |
| H5 | The pipeline does not leak labels: on shuffled labels every control stays near the majority-class rate. | each control is within 4 points of the majority rate |
| H6 | The protocol cannot resolve small differences: the smallest paired gap detected at 80% power is above 4 points. | the value for C1 is above 4 points on both datasets |

A contrast is the first method minus the second, in accuracy points, on the same graphs:

| | contrast |
|---|---|
| C1 | `qek_1us_global` minus `wl` |
| C2 | `qek_1us_local` minus `wl_labeled` |
| C3 | `qek_1us_global_pooled` minus `qek_1us_global` |
| C4 | `qek_1us_local_pooled` minus `qek_1us_local` |
| C5 | `qek_1us_global` minus `size` |
| C6 | `qek_1us_global` minus `hardcore` |
| C7 | `qek_1us_global_pooled` minus `hardcore_pooled` |
| C8 | `qek_1us_global_pooled` minus the best classical method |
| C9 | `qek_1us_local_pooled` minus the best classical method |

The best classical method is the classical one with the highest accuracy on that dataset, picked on the same results, which favours the classical side. The 2 microsecond runs are a sensitivity check and carry no hypothesis. Pooling is my own definition (the mean of the kernels of all saved times), not necessarily the one of the paper.

## Data

The archives hold, for every graph, its atom types, edges and label, and the shots measured at 20 saved times (1,000 shots each) for four settings: 1 or 2 microseconds, global or local detuning. MUTAG has 188 graphs (125 positive, 63 negative) and PTC_FM 332 of the 349 graphs of the benchmark file shipped with the `qek` library (135 positive, 197 negative). The title of the record says real hardware while its readme describes the runs as emulation, so they are treated here as published features of unknown provenance. The record states no licence. `rydkernel fetch` downloads the eight archives and checks their size and md5 against values pinned in the code; the data are not stored in this repository.

## Methods

- `qek_*`: the histogram of the number of excited atoms per shot, the same feature as the `qek` library, and the kernel exp(-mu JS) with JS the Jensen-Shannon divergence in nats. Last saved time, or `_pooled` over all saved times.
- `size`: number of nodes and edges, RBF kernel. `degree`: share of nodes of each degree, RBF kernel.
- `wl`, `wl_labeled`: Weisfeiler-Lehman subtree kernel of depth 0 to 5, without and with atom types, cosine-normalised. Bond types are ignored.
- `hardcore`, `hardcore_pooled`: the classical counterpart of Rydberg blockade. Each independent set of size k has weight fugacity^k, the independent sets are counted exactly, and the histogram of set sizes goes through the same kernel as the QEK, at one fugacity or pooled over eight.
- `gin`: a graph isomorphism network (3 layers, 32 units, 60 epochs), no hyperparameter search.
- `majority`: the commonest class of the training folds.

Every kernel method is a support vector machine on a precomputed Gram matrix. Five repeats of stratified 10-fold cross-validation; inside each training part a stratified 5-fold selects C in {0.1, 1, 10, 100} and the kernel setting (mu, fugacity, depth or gamma), the first of equal scores winning. Accuracy is averaged per graph over the repeats and resampled by graph (2,000 draws) for the 95% intervals; a paired difference resamples the same graphs for both methods. The smallest gap detected at 80% power is 2.8 times the bootstrap standard error of the difference. Controls: `qek_1us_global`, `wl_labeled` and `size` again on one fixed permutation of the labels.

## Results

<!-- results:start -->

Not run yet.

<!-- results:end -->

## Run

```
uv sync --extra gnn
uv run rydkernel fetch
uv run rydkernel evaluate --jobs 4
uv run rydkernel report --readme README.md
```

`evaluate` takes the archives from `work/raw` and writes per-graph outcomes to `results/`; `report` rebuilds the tables and the hypothesis statuses from those files alone. `RYDKERNEL_NO_PROXY=1` makes `fetch` connect without a proxy. The tests run with `uv run pytest` and need no data.

## Status and limits

Written before the evaluation. The list is completed with the results.

## Licence

MIT.
