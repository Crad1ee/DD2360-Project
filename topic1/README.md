# Topic 1 · Profiling GPT-2 training

**Jiahao Yao, profiling extension to the [team revision 6ebc4f2](https://github.com/KisekiSong/DD2360-Project/tree/6ebc4f2ecc75aaa0afb7279cb29699fea51285d7).** The trainer, V4, input checks and original RTX results are from the team repository. This addition generates an instrumented copy in build/, runs a separate T4 comparison, and checks its results against raw evidence. The original source and timing tables remain unchanged. Codex assisted with instrumentation, execution, analysis and drafting.

[One-page comparison](Topic1_Profile.pdf) · [Report section](profiling.tex) · [Colab notebook](DD2360_Topic1.ipynb) · [Tables](tables)

## What should be optimized?

Backpropagation accounted for 61.8% of the original projected GPU step. Within the selected forward path, the 49 calls to kernel4 accounted for 77.0% of forward time and 28.2% of the update. The two MLP projections together were larger than the vocabulary head. Accelerating the head alone would have left most of this opportunity untouched. The forward sites share a common interface and avoid changing the gradient kernels.

| GPU projection, mean ms/update | Calls | kernel4 | V4 with casts | Saved |
|---|---:|---:|---:|---:|
| QKV | 12 | 49.90 | 14.79 | 35.12 |
| Attention output | 12 | 16.85 | 5.45 | 11.40 |
| MLP expansion | 12 | 65.50 | 19.35 | 46.15 |
| MLP contraction | 12 | 65.15 | 19.98 | 45.17 |
| Vocabulary | 1 | 91.91 | 21.84 | 70.06 |
| **Forward linear total** | **49** | **289.31** | **81.42** | **207.89** |
| Entire forward, including linear | 1 | 375.56 | 167.43 | 208.13 |
| Backward | 1 | 634.24 | 660.76 | −26.52 |
| Entire update | 1 | 1026.86 | 845.25 | 181.61 |

Nsight Systems 2025.3.1 captured updates 6–10 only, using the CUDA profiler API and nested NVTX ranges. Each site sums its GPU projections over the five updates, divided by five. Child ranges are included in parents. Adding the first six rows to forward would double-count them. The 245 kernel4 launches became 245 V4 launches and 490 conversion launches. Per update, V4 products took 69.98 ms and casts took 11.34 ms. The projected 81.42 ms also includes about 0.10 ms of gaps within the ranges. The tables use unrounded inputs.

Holding the remaining work fixed predicts 1026.86 / (1026.86 − 207.89) = 1.254×. The projected ratio was 1.215×. The extra 26.52 ms observed in the unchanged backward path accounts for most of the discrepancy in the traces. We cannot infer its cause from two captures. Backward now occupies 78.2% of the projected step. A useful next experiment is to separate the input-gradient and weight-gradient SGEMMs inside matmul_backward. Fusing away all 98 conversions could save at most 11.34 ms of kernel time under this model.

## Tensor Core check

Nsight Compute sampled the first MLP expansion in update 2 on each path. The NVTX stack was update → forward → up. On V4 we skipped the two cast launches. The selected kernels were matmul_forward_kernel4 and wmma_v4 with bias. Profiling replays were kept separate from timing.

| Metric, one T4 launch | kernel4 | V4 |
|---|---:|---:|
| Tensor pipeline instructions | 0 | 9,437,184 |
| SM throughput, % sustained peak | 72.63 | 39.39 |
| DRAM throughput, % sustained peak | 18.31 | 31.35 |
| Achieved occupancy, % | 48.62 | 24.83 |
| Registers per thread | 123 | 141 |

The original kernel had relatively low DRAM activity. We tested the team's Tensor Core implementation and observed explicit Tensor instructions. Lower warp residency coincided with shorter execution. The counters alone cannot isolate the effect of reuse, precision or register pressure. The T4 and Ada instruction counts refer to different architectures and kernels. No cross-device counter ratio is used.

## Independent host timing and baseline

Four fresh processes used kernel4, V4, V4, kernel4 in that order. The trainer used the original B=4, T=1024, 12 blocks, learning rate 0.0003, shuffle seed 42, checkpoint and data hashes. Each process evaluated seven batches before training and stopped immediately after update 20. Both time windows exclude validation. The printed denominator 74 is the full epoch length. No final validation at 20 was performed in this bounded comparison.

| Updates 6–20 | kernel4 ms | V4 ms | Throughput gain |
|---|---:|---:|---:|
| Pair A | 1179.94 | 1014.19 | 16.34% |
| Pair B, reverse order | 1226.10 | 1016.87 | 20.58% |
| Pooled, 30 measured steps per backend | 1203.02 | 1015.53 | 18.46% |

Throughput is 4,096,000 divided by mean ms per step, including data loading, both passes, gradient clearing, optimizer and synchronization. This gives 3,405 and 4,033 tokens/s. Including all 20 steps gives +18.31%. Using the final ten gives +18.60%. Two short pairs with uncontrolled clocks cannot resolve small differences. The wall-clock and GPU-projected runs have different time bases.

The archived [earlier untouched llm.c run](reference/upstream.txt) on a separate T4 used the same training inputs and upstream revision f1e2ace. Comparing the first 20 training losses in each kernel4 run gives a maximum difference of 0.000003, below 0.0001. This is a trajectory check. The earlier reference used four validation batches, so its validation loss and timings are excluded. [Setup](reference/setup.txt) and SHA-256 files preserve the original build and input identifiers. The training code uses unmodified upstream headers.

## Reproduce

From the repository root, Python 3.9+ is sufficient for archived analysis. The six regression tests check the results, corrupted inputs, and the two embedded notebook scripts. The binary Nsight Systems reports can also be opened in the GUI.

~~~sh
make verify
python3 topic1/analyse.py
python3 topic1/test_profile.py
# Optional vector chart, requires ReportLab
python3 topic1/figure.py
~~~

For fresh data, use the supplied Colab notebook with a T4, or run the commands below on Linux with CUDA 13, NVTX3, Nsight Systems, Nsight Compute counter access, Git, curl and Python 3.9+. The collector creates a new run directory. Substitute its name for RUN below. The new tables go to a separate destination. Check launch names and counter support again on other GPUs.

~~~sh
bash topic1/collect.sh
python3 topic1/analyse.py runs/RUN runs/RUN/tables
~~~

The notebook fetches the pinned public trainer and embeds the two collection scripts. It downloads the temporary run as a ZIP. The recorded files under t4/ came from that execution. The analyzer verifies the recorded file hashes, source hashes and generated trainer. The profiler text files preserve raw counters and GPU activity. Never use the profiler runs' printed step times as benchmark results.

## Integrating the report

Add profiling.tex to sections/ and replace only the Topic 1 comment in main.tex with the following line.

~~~tex
\input{sections/profiling}
~~~

The merged preview covers the report as downloaded on January 1 plus this section. Topic 4 and individual contribution statements remain for the team. The main RTX report uses the owner’s separate three-run series (+32.96%). The repository's earlier two-run data (+32.91%) and this T4 check (+18.46%) have distinct provenance. Do not combine their timings.
