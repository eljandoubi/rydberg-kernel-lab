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

- `qek_*`: the histogram of the number of excited atoms per shot and the kernel exp(-mu JS), with JS the Jensen-Shannon divergence in nats. Last saved time, or `_pooled` over all saved times. The histogram keeps the bin where every atom is excited; the `qek` library empties it (see the cross-check below), and `qek_1us_global_library` applies the library's convention.
- `size`: number of nodes and edges, RBF kernel. `degree`: share of nodes of each degree, RBF kernel.
- `wl`, `wl_labeled`: Weisfeiler-Lehman subtree kernel of depth 0 to 5, without and with atom types, cosine-normalised. Bond types are ignored.
- `hardcore`, `hardcore_pooled`: the classical counterpart of Rydberg blockade. Each independent set of size k has weight fugacity^k, the independent sets are counted exactly, and the histogram of set sizes goes through the same kernel as the QEK, at one fugacity or pooled over eight.
- `gin`: a graph isomorphism network (3 layers, 32 units, 60 epochs), no hyperparameter search.
- `majority`: the commonest class of the training folds.

Every kernel method is a support vector machine on a precomputed Gram matrix. Five repeats of stratified 10-fold cross-validation; inside each training part a stratified 5-fold selects C in {0.1, 1, 10, 100} and the kernel setting (mu, fugacity, depth or gamma), the first of equal scores winning. Accuracy is averaged per graph over the repeats and resampled by graph (2,000 draws) for the 95% intervals; a paired difference resamples the same graphs for both methods. The smallest gap detected at 80% power is 2.8 times the bootstrap standard error of the difference. Controls: `qek_1us_global`, `wl_labeled` and `size` again on one fixed permutation of the labels.

## Results

`rydkernel report` builds the tables from `results/outcomes_*.npz`. The column "minus majority", the exploratory contrasts E1 to E3 (the 2 microsecond counterparts of C1, C2 and C5) and the method `qek_1us_global_library` with its contrast E4 (the library's histogram convention minus the convention used here) were added after the results were seen. `qek_1us_global_library` was run last and merged into the stored outcomes by `rydkernel evaluate --only`; the outcomes of the other methods are unchanged.

<!-- results:start -->

### MUTAG: 188 graphs, majority class 66.5%

| method | accuracy % [95% interval] | minus majority, points [95% interval] | balanced accuracy % | AUC | sd over repeats |
|---|---|---|---|---|---|
| majority | 66.5 [59.6, 73.4] | n/a | 50.0 | n/a | 0.0 |
| size | 85.3 [80.4, 89.9] | +18.8 [+11.6, +26.2] | 83.3 | 0.891 | 1.9 |
| degree | 79.4 [74.1, 84.6] | +12.9 [+5.0, +21.0] | 78.0 | 0.870 | 1.3 |
| wl | 87.2 [83.0, 91.5] | +20.7 [+13.8, +27.9] | 84.9 | 0.941 | 1.2 |
| wl_labeled | 84.7 [80.2, 88.9] | +18.2 [+11.1, +25.9] | 83.4 | 0.934 | 0.4 |
| hardcore | 82.9 [78.1, 87.6] | +16.4 [+9.8, +23.3] | 79.7 | 0.883 | 2.5 |
| hardcore_pooled | 81.0 [76.1, 85.9] | +14.5 [+7.4, +21.7] | 78.3 | 0.877 | 2.2 |
| qek_1us_global | 82.7 [77.8, 87.7] | +16.2 [+9.7, +23.1] | 78.9 | 0.850 | 0.8 |
| qek_1us_global_pooled | 81.9 [76.9, 86.8] | +15.4 [+8.5, +22.7] | 78.7 | 0.879 | 1.2 |
| qek_1us_local | 83.3 [78.0, 88.2] | +16.8 [+10.3, +23.4] | 79.3 | 0.882 | 1.4 |
| qek_1us_local_pooled | 83.7 [78.8, 88.3] | +17.2 [+10.4, +24.3] | 80.7 | 0.894 | 0.8 |
| qek_2us_global | 86.9 [82.2, 91.3] | +20.4 [+13.1, +27.6] | 85.4 | 0.889 | 1.1 |
| qek_2us_global_pooled | 84.8 [80.2, 89.6] | +18.3 [+11.7, +25.3] | 81.9 | 0.887 | 0.9 |
| qek_2us_local | 86.2 [81.5, 90.5] | +19.7 [+12.8, +26.7] | 83.5 | 0.917 | 0.7 |
| qek_2us_local_pooled | 85.2 [80.6, 89.7] | +18.7 [+11.5, +26.2] | 83.1 | 0.911 | 1.0 |
| gin | 81.2 [76.7, 85.6] | +14.7 [+7.3, +22.1] | 79.6 | 0.898 | 1.6 |
| qek_1us_global_library | 82.7 [77.8, 87.7] | +16.2 [+9.7, +23.1] | 78.9 | 0.850 | 0.8 |
| qek_1us_global@shuffled | 66.0 [59.4, 72.7] | n/a | 49.8 | 0.479 | 0.5 |
| wl_labeled@shuffled | 65.5 [58.8, 72.1] | n/a | 49.4 | 0.466 | 1.0 |
| size@shuffled | 66.5 [59.6, 73.4] | n/a | 50.0 | 0.498 | 0.0 |

| contrast | first minus second, points [95% interval] | smallest gap at 80% power |
|---|---|---|
| C1: qek_1us_global minus wl | -4.6 [-9.5, +0.4] | 7.1 |
| C2: qek_1us_local minus wl_labeled | -1.4 [-6.7, +3.9] | 7.6 |
| C3: qek_1us_global_pooled minus qek_1us_global | -0.7 [-3.3, +1.6] | 3.6 |
| C4: qek_1us_local_pooled minus qek_1us_local | +0.4 [-2.3, +3.1] | 3.9 |
| C5: qek_1us_global minus size | -2.7 [-5.6, +0.3] | 4.3 |
| C6: qek_1us_global minus hardcore | -0.2 [-2.7, +2.6] | 3.7 |
| C7: qek_1us_global_pooled minus hardcore_pooled | +1.0 [-1.2, +3.1] | 3.1 |
| C8: qek_1us_global_pooled minus wl | -5.3 [-10.1, -0.7] | 6.6 |
| C9: qek_1us_local_pooled minus wl | -3.5 [-8.0, +1.1] | 6.3 |

Exploratory contrasts, added after the results were seen:

| contrast | first minus second, points [95% interval] | smallest gap at 80% power |
|---|---|---|
| E1: qek_2us_global minus wl | -0.3 [-5.5, +4.8] | 7.2 |
| E2: qek_2us_local minus wl_labeled | +1.5 [-3.5, +6.8] | 7.2 |
| E3: qek_2us_global minus size | +1.6 [-1.2, +4.6] | 4.0 |
| E4: qek_1us_global_library minus qek_1us_global | +0.0 [+0.0, +0.0] | 0.0 |

### PTC_FM: 332 graphs, majority class 59.3%

| method | accuracy % [95% interval] | minus majority, points [95% interval] | balanced accuracy % | AUC | sd over repeats |
|---|---|---|---|---|---|
| majority | 59.3 [53.9, 64.5] | n/a | 50.0 | n/a | 0.0 |
| size | 63.2 [58.2, 67.7] | +3.9 [-0.9, +8.5] | 58.4 | 0.659 | 0.8 |
| degree | 58.7 [53.9, 63.5] | -0.6 [-4.2, +3.1] | 52.6 | 0.602 | 1.6 |
| wl | 57.4 [53.0, 61.7] | -1.9 [-5.4, +1.6] | 51.7 | 0.561 | 1.0 |
| wl_labeled | 63.4 [59.2, 67.7] | +4.1 [-0.3, +8.5] | 58.6 | 0.654 | 1.7 |
| hardcore | 62.0 [57.1, 66.7] | +2.7 [-1.8, +7.0] | 56.7 | 0.621 | 0.5 |
| hardcore_pooled | 60.8 [55.9, 65.5] | +1.5 [-3.6, +6.7] | 56.6 | 0.594 | 1.1 |
| qek_1us_global | 58.0 [53.3, 62.7] | -1.4 [-6.1, +3.3] | 53.2 | 0.593 | 1.4 |
| qek_1us_global_pooled | 58.9 [54.2, 63.6] | -0.4 [-5.2, +4.5] | 54.2 | 0.588 | 1.2 |
| qek_1us_local | 61.7 [57.1, 66.4] | +2.3 [-1.7, +6.6] | 56.1 | 0.607 | 1.5 |
| qek_1us_local_pooled | 62.9 [58.3, 67.4] | +3.6 [-0.9, +7.8] | 57.7 | 0.627 | 1.2 |
| qek_2us_global | 56.9 [52.3, 61.5] | -2.4 [-6.6, +2.0] | 51.5 | 0.560 | 1.6 |
| qek_2us_global_pooled | 57.8 [53.4, 62.2] | -1.5 [-5.9, +3.1] | 53.1 | 0.598 | 1.1 |
| qek_2us_local | 58.4 [53.9, 62.9] | -0.9 [-5.9, +4.0] | 54.3 | 0.594 | 2.0 |
| qek_2us_local_pooled | 62.4 [58.1, 66.9] | +3.1 [-1.9, +8.1] | 58.6 | 0.663 | 1.6 |
| gin | 60.4 [55.8, 64.9] | +1.1 [-1.8, +4.2] | 53.4 | 0.593 | 0.9 |
| qek_1us_global_library | 56.9 [52.2, 61.5] | -2.4 [-7.1, +2.3] | 52.1 | 0.592 | 1.1 |
| qek_1us_global@shuffled | 56.4 [52.0, 60.9] | n/a | 50.3 | 0.539 | 1.3 |
| wl_labeled@shuffled | 58.0 [52.9, 62.8] | n/a | 49.2 | 0.453 | 1.3 |
| size@shuffled | 56.9 [52.3, 61.5] | n/a | 50.2 | 0.548 | 1.0 |

| contrast | first minus second, points [95% interval] | smallest gap at 80% power |
|---|---|---|
| C1: qek_1us_global minus wl | +0.5 [-2.8, +3.8] | 4.7 |
| C2: qek_1us_local minus wl_labeled | -1.7 [-5.5, +2.0] | 5.3 |
| C3: qek_1us_global_pooled minus qek_1us_global | +1.0 [-0.8, +2.8] | 2.5 |
| C4: qek_1us_local_pooled minus qek_1us_local | +1.2 [-1.2, +3.7] | 3.5 |
| C5: qek_1us_global minus size | -5.2 [-8.1, -2.3] | 4.1 |
| C6: qek_1us_global minus hardcore | -4.0 [-6.5, -1.9] | 3.4 |
| C7: qek_1us_global_pooled minus hardcore_pooled | -1.9 [-3.7, -0.2] | 2.5 |
| C8: qek_1us_global_pooled minus wl_labeled | -4.5 [-8.4, -0.4] | 5.6 |
| C9: qek_1us_local_pooled minus wl_labeled | -0.5 [-4.2, +3.1] | 5.2 |

Exploratory contrasts, added after the results were seen:

| contrast | first minus second, points [95% interval] | smallest gap at 80% power |
|---|---|---|
| E1: qek_2us_global minus wl | -0.5 [-3.3, +2.5] | 4.1 |
| E2: qek_2us_local minus wl_labeled | -5.0 [-9.3, -0.7] | 6.2 |
| E3: qek_2us_global minus size | -6.3 [-9.2, -3.2] | 4.2 |
| E4: qek_1us_global_library minus qek_1us_global | -1.0 [-1.9, -0.2] | 1.2 |

### Hypotheses

| | status |
|---|---|
| H1 | contradicted |
| H2 | contradicted |
| H3 | contradicted |
| H4 | contradicted |
| H5 | supported |
| H6 | supported |

<!-- results:end -->

## Reading

Four of the six hypotheses are contradicted (H1 to H4); H5 and H6 hold.

- H1: on MUTAG the 1 microsecond kernel is 4.6 points below WL (C1, interval -9.5 to +0.4); on PTC_FM the two are level (+0.5).
- H2: no pooled kernel beats the best classical method. C8 is -5.3 [-10.1, -0.7] and C9 -3.5 [-8.0, +1.1] on MUTAG, -4.5 [-8.4, -0.4] and -0.5 [-4.2, +3.1] on PTC_FM.
- H3: the size of the graph is ahead of the kernel, not level with it: by 2.7 points on MUTAG (C5, -2.7 [-5.6, +0.3]) and by 5.2 on PTC_FM (-5.2 [-8.1, -2.3]).
- H4: the hard-core gas matches the kernel on MUTAG (C6, -0.2 [-2.7, +2.6]) and is 4.0 points ahead on PTC_FM (-4.0 [-6.5, -1.9]). In these two datasets the 1 microsecond kernel scores no higher than a classical statistic of the same graph.

On MUTAG every method is 13 to 21 points above the majority class (66.5%), and the size of the graph alone reaches 85.3% [80.4, 89.9] against 82.7% [77.8, 87.7] for the 1 microsecond kernel. The 2 microsecond global kernel reaches 86.9% and is level with WL (E1, -0.3 [-5.5, +4.8], exploratory).

On PTC_FM no method separates from the majority class (59.3%). The largest gaps are +4.1 [-0.3, +8.5] for `wl_labeled`, +3.9 [-0.9, +8.5] for `size` and +3.6 [-0.9, +7.8] for `qek_1us_local_pooled`; 332 graphs do not resolve the ranking of the methods.

Across C1 to C9 the smallest gap that the protocol detects at 80% power is between 2.5 and 7.6 points. On a dataset of this size an acceptance criterion against a client's baseline has to be an interval against the best simple method (size, degree, WL or hard-core), not a point estimate.

## Cross-check with the library

`scripts/crosscheck_qek.py` compares this code with `quantum-evolution-kernel` 0.3.4 and Pulser 1.5.7 on the 279-graph PTC_FM sample that ships with the library (one Pulser sequence and 1,000 shots per graph). It needs the library, is not part of the tests, and writes `results/crosscheck_qek.json`.

- Kernel. On the first 100 graphs, the Gram matrix of `FastQEK` differs from the one built here by up to 0.0026, 0.016 and 0.033 for mu = 1, 10 and 100. One convention explains it: the library empties the bin where every atom is excited (and scipy's Jensen-Shannon distance rescales what is left), this study keeps it. Two of the 100 graphs have shots in that bin, at most 0.1% of them. With the bin emptied, the two matrices agree to 3e-14.
- Effect on the accuracy. Contrast E4 compares the two conventions on the Zenodo features, 1 microsecond, global detuning: the predictions on MUTAG are the same (+0.0 [+0.0, +0.0]), and the library's convention is 1.0 point lower on PTC_FM (-1.0 [-1.9, -0.2]). The hypotheses H1 to H6 use the kernel as defined here.
- Emulation. The 96 sequences of the sample with at most 8 atoms were simulated again with Pulser's `QutipEmulator` (no noise, 20,000 shots each). For 93 of them the excitation histogram of the shipped shots lies inside the distance that 1,000 shots of the emulated distribution would show by chance (95th percentile); about 5 of 96 would fall outside by chance alone and 3 did. The median distance is 0.018 against a median band of 0.037. The shipped shots are consistent with noiseless emulation for these registers.

The Zenodo documents (checked on all 2,080) hold the atom positions, the correlation matrices and the shots but no pulse sequence, so the emulation check does not cover the features used in the study, and registers of 9 to 25 atoms were not simulated.

## Run

```
uv sync --extra gnn
uv run rydkernel fetch
uv run rydkernel evaluate --jobs 4
uv run rydkernel report --readme README.md
```

`evaluate` takes the archives from `work/raw` and writes per-graph outcomes to `results/`; with `--only NAME ...` it runs the named methods and adds them to the stored outcomes. `report` rebuilds the tables and the hypothesis statuses from those files alone. `RYDKERNEL_NO_PROXY=1` makes `fetch` connect without a proxy. The tests run with `uv run pytest` and need no data. `scripts/mutants.py` applies hand-made faults to a copy of the code, one at a time, and lists those that the tests miss.

## Status and limits

- The features are the authors' published, emulated ones, run once each at 1,000 shots. Nothing here was run on a quantum processor, and the results say nothing about device noise, other graph tasks or other datasets.
- The protocol is mine: nested selection of C and of the kernel setting inside each training fold, the grids written in `families.py` and `protocol.py`. The numbers are not comparable one to one with tables that select hyperparameters differently, and I did not compare them with the paper's tables.
- Pooling is my own definition. The generalised-distance quantum-correlation kernel of the paper is not implemented, and the local-detuning runs enter only through the authors' feature files.
- The classical side is partial: Weisfeiler-Lehman kernels without bond types, size, degree shares, one hard-core gas and an untuned GIN. Shortest-path, random-walk and graphlet kernels were not run. The best classical method is picked on the same results, which favours it.
- MUTAG has 188 graphs and PTC_FM 332: the 95% intervals are about 10 points wide, and the controls on shuffled labels use a single fixed permutation.
- The Zenodo title says real hardware and its readme says emulation; the data were used as published and their provenance was not checked.
- The 99 tests need no data and cover 98% of the code (the CI floor is 90%). `scripts/mutants.py` applies 67 hand-made faults one at a time and the tests catch all 67 (`results/mutants.txt`). A first run of 53 faults missed two: the order of the neighbour colours in Weisfeiler-Lehman got a test, and a tie-break fault that behaved like the original code was replaced.

## Licence

MIT.
