# Experiment records

[Back to the project](../README.md) · [Environment and hashes](env.txt) · [Recompute the CSV tables](../scripts/summary.py)

Run `make verify` from the repository root to check the matrix and logit counts and compare the three summary tables with their underlying logs. This command uses only the Python standard library. The recorded environment includes the original llm.c build command and executable hash. The project Makefile places newly built binaries under `build/`.

## Training

The [trainer](../train_gpt2_fp32.cu) restarted from the same GPT-2 124M checkpoint in each run, with TinyShakespeare, batch size 4, sequence length 1,024 and a learning rate of 0.0003. Runs proceeded in the order shown below. The validation loss uses seven batches per evaluation.

| Log | ms/step | Final training loss | Final validation loss |
|---|---:|---:|---:|
| [kernel4 A](train_kernel4_a.txt) | 131.885 | 3.381491 | 3.476677 |
| [V4 A](train_v4_a.txt) | 99.438 | 3.380989 | 3.476840 |
| [V1](train_v1.txt) | 191.847 | 3.381337 | 3.477063 |
| [V4 B](train_v4_b.txt) | 99.587 | 3.381595 | 3.477058 |
| [kernel4 B](train_kernel4_b.txt) | 132.647 | 3.381491 | 3.477087 |

The host timer covers batch loading, forward, backward, parameter updates and device synchronisation. Validation and sampling fall outside the timer. The [training table](training.csv) includes all 74 steps per run, including the first. For each of kernel4 and V4, throughput equals 4,096 divided by the mean step time in seconds across both runs. Time per step fell by 24.76%, which corresponds to 32.91% more tokens per second.

## Single-layer comparison

The [version benchmark](../dev/cuda/bench_wmma.cu) uses M = 4,096, N = 3,072 and K = 768. Kernel4 reads FP32. V1–V4 read preconverted FP16. After 10 warm-up calls, CUDA events time 100 calls per round. The order rotates across 10 rounds. The table reports the median of the round means. TFLOPS count 2MNK operations per GEMM, excluding the bias additions.

| Kernel | No bias (ms) | With bias (ms) | With bias (TFLOPS) |
|---|---:|---:|---:|
| kernel4 | 0.8558 | 0.8569 | 22.56 |
| V1 | 1.3315 | 1.3326 | 14.50 |
| V2 | 1.0582 | 1.0605 | 18.23 |
| V3 | 1.0835 | 1.0872 | 17.78 |
| V4 | 0.1758 | 0.1743 | 110.87 |

See the [unbiased run](gemm.txt), [biased run](bias.txt) and [CSV](kernels.csv). The two runs are independent. The small timing difference between V4 with and without bias does not establish that adding bias improves speed.

## Five GPT-2 shapes

The [layer benchmark](../experiments/bench.cu) uses M = 4,096 throughout. Its pure GEMM series excludes bias and conversion. The full linear series starts with FP32 inputs, converts both matrices for V4, and includes bias in every layer except the vocabulary head. Each series has 10 warm-ups, then 24 rounds for MLP expansion and 12 for other layers. The [raw observations](timing.txt) record calls per round and numerical comparisons.

| Layer | N × K | Full kernel4 (ms) | Full V4 (ms) | Full speedup | V4 GEMM as % of cuBLASLt throughput |
|---|---:|---:|---:|---:|---:|
| QKV | 2304 × 768 | 0.6721 | 0.1700 | 3.95× | 91.17% |
| Attention projection | 768 × 768 | 0.2331 | 0.0596 | 3.91× | 84.16% |
| MLP expansion | 3072 × 768 | 0.8982 | 0.2207 | 4.07× | 85.49% |
| MLP contraction | 768 × 3072 | 0.8927 | 0.3347 | 2.67× | 79.51% |
| Vocabulary head | 50304 × 768 | 14.0514 | 3.1495 | 4.46× | 102.65% |

The [layer CSV](layers.csv) gives all timings in milliseconds. cuBLASLt used the first heuristic choice with a 32 MiB workspace. The vocabulary head exceeded that configuration in this run. Other algorithms and hardware can change the ranking.

## Profiling and earlier versions

The [V2 and V4 profile](profile.csv) retains the nine selected Nsight Compute counters for five launches each after ten warm-ups. The [profiler](../experiments/profile.cu) uses the unbiased MLP expansion shape. Cache flushing and clock locking were disabled. Profiling ran separately from CUDA event timing.

- V2 recorded a median of 18,923,119 shared-memory load bank conflicts per GEMM. V4 recorded 116,462, a 99.38% reduction. The Tensor Core instruction count remained at 4,718,592.
- The [earlier V3 experiment](history/v3.txt) isolated padding. Compared with V2, V3 reduced load bank conflicts by 99.88% while store bank conflicts rose by 46.99% and median time increased by 2.86%. V4 also changed tiling, vectorisation and reuse, so the timing improvement cannot be attributed to padding alone.

The [V1](history/v1.txt), [V2](history/v2.txt) and [V3](history/v3.txt) records used earlier benchmark revisions. The V3 log ends before its embedded temporary validation source. Historical runs are kept separate from the final tables.

## Numerical checks

[Matrix tests](../experiments/check.cu) use seed 42, rounded FP16 inputs and both bias settings. Six small shapes use a CPU FP64 reference and five GPT-2 shapes use cuBLAS with FP16 operands and FP32 accumulation. The host adds the reference bias. Results must be finite, match V2 bitwise and satisfy `abs(error) <= 1e-4 + 1e-5 * abs(reference)`. Of the [22 cases](check.txt), 18 used V4 and four used the V1 fallback.

[Logit checks](../experiments/logits.cu) cover the first validation batch with the same weights and exclude padding beyond the 50,257 valid vocabulary entries. The [log](logits.txt) reports the relative L2 error and top-token agreement. Compute Sanitizer covered only the small matrix cases. See [memcheck](memcheck.txt), [initcheck](initcheck.txt), [racecheck](racecheck.txt) and [synccheck](synccheck.txt).

```bash
make build/check
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 85 ./build/check --small
for tool in initcheck racecheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 85 ./build/check --small
done
bash scripts/profile.sh
```
