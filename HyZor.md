# HyZor: Correlation- and Nonconvexity-Preserving Forward Verification of Neural Networks

Forward verification scales by propagating one abstract state through a neural network, but it can lose decisive information when values that share latent uncertainty are propagated separately and later recombined, or when a nonconvex activation set is replaced by a single convex approximation.

HyZor is a forward verifier based on latent-coherent Hybrid Zonotopes (HZs). Persistent identities make shared continuous and binary factors refer to the same latent choices across separately propagated states, preserving dependencies when branches rejoin. HyZor combines this graph semantics with a projected exact ReLU formulation, configurable sound segment-wise enclosures for sigmoid and tanh, and sparse CSR storage for large HZ representations.

## A. Implementation in ACT

| Component | Source | Responsibility |
|---|---|---|
| Configuration | [`act/config/config.py`](https://github.com/SVF-tools/ACT/blob/main/act/config/config.py) | HybridZ timeout, tolerance, representation limits, smooth-segment count, and fused sigmoid-affine setting. |
| Transformer orchestration | [`act/back_end/hybridz_tf/hybridz_tf.py`](https://github.com/SVF-tools/ACT/blob/main/act/back_end/hybridz_tf/hybridz_tf.py) | Registers HybridZ transfer functions and manages dense/sparse graph state. |
| MLP and structural operators | [`act/back_end/hybridz_tf/tf_mlp.py`](https://github.com/SVF-tools/ACT/blob/main/act/back_end/hybridz_tf/tf_mlp.py) | Affine and structural propagation, aligned joins, exact compressed ReLU, and smooth-activation enclosures. |
| CNN operators | [`act/back_end/hybridz_tf/tf_cnn.py`](https://github.com/SVF-tools/ACT/blob/main/act/back_end/hybridz_tf/tf_cnn.py) | Convolution, transposed convolution, pooling, and related shape operators. |
| Transformer operators | [`act/back_end/hybridz_tf/tf_transformer.py`](https://github.com/SVF-tools/ACT/blob/main/act/back_end/hybridz_tf/tf_transformer.py) | HybridZ propagation for supported transformer and attention operators. |
| HZ representation and solver | [`act/back_end/solver/solver_hz.py`](https://github.com/SVF-tools/ACT/blob/main/act/back_end/solver/solver_hz.py) | Dense and sparse HZ representations, bound computation, MILP lowering, and three-valued verdict generation. |
| Graph propagation | [`act/back_end/analyze.py`](https://github.com/SVF-tools/ACT/blob/main/act/back_end/analyze.py) | Propagates ACT facts together with HybridZ side state through the computation graph. |
| Verdict dispatch | [`act/back_end/verifier.py`](https://github.com/SVF-tools/ACT/blob/main/act/back_end/verifier.py) | Passes the final HZ and output specification to the standalone HybridZ solver. |


## B. Artifact and Script Parameters

The artifact pins the evaluated source revision, software environment, solver versions, benchmark inputs, and commands. Per-instance records contain the final verdict, wall-clock time, available final-state summaries, and concrete validation result for every reported counterexample.

### Installation and quick check

```bash
git clone --recursive https://github.com/SVF-tools/ACT.git
cd ACT
conda env create -f environment.yml
conda activate act-py312

python -m act.pipeline \
  --verify netfactory \
  --networks layer_testing_matmul \
  --solvers hybridz \
  --device cpu \
  --dtype float64
```

Selecting `--solvers hybridz` automatically selects the HybridZ transformer. For exact paper reproduction, check out the immutable artifact revision rather than an unpinned moving branch.

### Commands for the evaluated families

Run each command from the pinned ACT source root after setting `OUT` to a writable output directory. The datasets are collected form VNNCOMP 2025.

| Family | Complete command |
|---|---|
| `safenlp` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category safenlp_2024 --hybridz-workers 1 --hybridz-results-dir "$OUT/safenlp"` |
| `metaroom` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category metaroom_2023 --hybridz-workers 1 --hybridz-results-dir "$OUT/metaroom"` |
| `sat_relu` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category sat_relu --hybridz-workers 4 --hybridz-results-dir "$OUT/sat_relu"` |
| `malbeware` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category malbeware --hybridz-workers 4 --hybridz-results-dir "$OUT/malbeware"` |
| `cersyve` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category cersyve --hybridz-workers 2 --hybridz-results-dir "$OUT/cersyve"` |
| `acasxu` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category acasxu_2023 --hybridz-workers 3 --hybridz-results-dir "$OUT/acasxu"` |
| `linearizenn` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category linearizenn_2024 --hybridz-workers 4 --hybridz-results-dir "$OUT/linearizenn"` |
| `tllverify` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category tllverifybench_2023 --hybridz-workers 6 --hybridz-results-dir "$OUT/tllverify"` |
| `cora` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category cora_2024 --hybridz-workers 2 --hybridz-results-dir "$OUT/cora"` |
| `relusplitter` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category relusplitter --hybridz-workers 1 --hybridz-results-dir "$OUT/relusplitter"` |
| `cgan` | `python -m act.pipeline --verify hybridz-benchmark --device cpu --dtype float64 --hybridz-timeout-cap 900 --category cgan_2023 --hybridz-workers 2 --hybridz-results-dir "$OUT/cgan"` |
| `dist_shift` | `python artifact/run_configurable_fused_sweep.py --benchmark-dir benchmarks/dist_shift_2023 --output-dir "$OUT/dist_shift" --ks 3 --workers 6 --total-timeout 300 --early-round-timeout 60 --first-batch 64 --next-batch 32 --final-at 96 --max-refined 112` |
| `vit` | `for shard in {0..7}; do python -m act.pipeline --verify vnnlib --category "vit_legacy_2025_${shard}" --max-instances 25 --solvers hybridz --device cuda --dtype float64 --timeout 100 --output "$OUT/vit_legacy/shard_${shard}.jsonl" >"$OUT/vit_legacy/shard_${shard}.log" 2>&1 & done; wait` |


### Evaluation protocol

- Each family uses one fixed configuration for all its instances; no setting is selected from an instance identifier or previous outcome.
- The reported paper runs use float64 arithmetic.
- Per-instance budgets come from the benchmark manifest and are capped as documented by the artifact.
- No verifier-level input splitting, random input sampling, PGD verdict, Gurobi, or post-`UNKNOWN` rescue contributes to a HyZor verdict.
- External witness and cross-tool audits are excluded from engine wall-clock time and cannot change an engine verdict.
- `dist_shift` uses the complete configurable fused sigmoid-affine `K=3` run;
  `vit` uses its pinned legacy-property protocol; the remaining 11 families
  retain their manifest-pinned runs.


## C. Evaluation Details

This section reproduces the detailed evaluation tables for all 2,413 instances from the 13 evaluated families.

### HyZor verdicts by family

`CERT + ADV = solved`. The `conflicts` column counts certificates contradicted by a validated counterexample in the independent audit; it is an observed consistency check, not a proof-certificate result.

| Benchmark | N | CERT | ADV | Solved | UNKNOWN | TIMEOUT | Conflicts |
|---|---:|---:|---:|---:|---:|---:|---:|
| `safenlp` | 1,080 | 432 | 647 | 1,079 | 1 | 0 | 0 |
| `sat_relu` | 100 | 50 | 50 | 100 | 0 | 0 | 0 |
| `malbeware` | 150 | 131 | 19 | 150 | 0 | 0 | 0 |
| `metaroom` | 100 | 94 | 1 | 95 | 0 | 5 | 0 |
| `acasxu` | 186 | 86 | 34 | 120 | 62 | 4 | 0 |
| `linearizenn` | 60 | 39 | 1 | 40 | 18 | 2 | 0 |
| `relusplitter` | 220 | 43 | 2 | 45 | 98 | 77 | 0 |
| `dist_shift` | 72 | 63 | 7 | 70 | 0 | 2 | 0 |
| `tllverify` | 32 | 5 | 12 | 17 | 15 | 0 | 0 |
| `cgan` | 21 | 5 | 8 | 13 | 8 | 0 | 0 |
| `cersyve` | 12 | 5 | 6 | 11 | 1 | 0 | 0 |
| `cora` | 180 | 20 | 20 | 40 | 9 | 131 | 0 |
| `vit` | 200 | 91 | 0 | 91 | 65 | 44 | 0 |
| **Total** | **2,413** | **1,064** | **807** | **1,871** | **277** | **265** | **0** |

### Cross-tool verdict breakdown

These are same-machine, engine-only reruns on the updated 2,413-instance set.

| Tool | CERT | ADV | UNKNOWN | TIMEOUT | ERROR | UNSUPPORTED | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HyZor** | 1,064 | 807 | 277 | 265 | 0 | 0 | **1,871** |
| abCROWN | 1,219 | 714 | 0 | 336 | 144 | 0 | 1,933 |
| NeuralSAT | 1,116 | 484 | 40 | 616 | 157 | 0 | 1,600 |
| nnenum | 630 | 729 | 0 | 486 | 568 | 0 | 1,359 |
| PyRAT | 1,045 | 128 | 209 | 926 | 105 | 0 | 1,173 |
| PyRAT-hz | 497 | 6 | 962 | 618 | 330 | 0 | 503 |
| NNV | 401 | 0 | 162 | 1,386 | 195 | 269 | 401 |
| CORA | 0 | 0 | 2,413 | 0 | 0 | 0 | 0 |

### Paired HyZor-abCROWN coverage and runtime

Instances are paired by benchmark, network, specification, and occurrence
index. The table uses the selected `K=3` result for `dist_shift`.

| Paired outcome | N | Composition |
|---|---:|---|
| Both solved | 1,694 | 980 CERT + 714 ADV |
| HyZor only | 177 | 84 CERT + 93 ADV |
| abCROWN only | 239 | 239 CERT |
| Neither | 303 | - |

Among the original 12 families, the 19 HyZor-only certificates coincide with abCROWN execution errors and are not interpreted as algorithmic superiority. On the 1,694 commonly solved instances, HyZor is faster on 1,270 (75.0%). The aggregate median is 2.29 seconds for HyZor and 3.85 seconds
for abCROWN, but the aggregate is dominated by `safenlp`; family-level trends are mixed.

| Family | Both solved | HyZor faster | Median HyZor (s) | Median abCROWN (s) |
|---|---:|---:|---:|---:|
| `safenlp` | 1,079 | 85.6% | 2.21 | 3.83 |
| `malbeware` | 149 | 67.1% | 3.70 | 4.50 |
| `sat_relu` | 99 | 89.9% | 1.64 | 4.22 |
| `metaroom` | 94 | 41.5% | 8.15 | 3.68 |
| `acasxu` | 86 | 94.2% | 1.71 | 4.10 |
| `dist_shift` | 63 | 0.0% | 23.12 | 3.33 |
| `linearizenn` | 39 | 46.2% | 5.28 | 3.49 |
| `relusplitter` | 24 | 16.7% | 13.62 | 3.80 |
| `cora` | 20 | 50.0% | 2.69 | 3.11 |
| `cersyve` | 5 | 60.0% | 4.97 | 4.17 |
| `tllverify` | 5 | 0.0% | 11.10 | 3.44 |
| `cgan` | 5 | 0.0% | 18.40 | 4.13 |
| `vit` | 26 | 7.7% | 37.76 | 8.09 |


### Recorded final HZ scale

Final HZ summaries are available for 1,457 instances across the evaluated families. Here `n_c`, `n_b`, and `m` denote continuous factors, binary factors, and constraint rows. Logging is branch-dependent, so this table is descriptive rather than a causal comparison of solved and unresolved cases.

| Family | Recorded | Median n_c | Median n_b | Median m |
|---|---:|---:|---:|---:|
| `safenlp` | 759 | 458 | 107 | 321 |
| `acasxu` | 156 | 308 | 76 | 228 |
| `relusplitter` | 65 | 2,612 | 259 | 777 |
| `sat_relu` | 100 | 780.5 | 184 | 552 |
| `malbeware` | 65 | 4,096 | 0 | 0 |
| `linearizenn` | 57 | 410 | 203 | 609 |
| `cora` | 34 | 1,190 | 97 | 291 |
| `cgan` | 12 | 1,802 | 899 | 2,697 |
| `cersyve` | 9 | 228 | 56 | 168 |
| `vit` | 200 | 4,993 | 154.5 | 721.5 |
