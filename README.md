# DD2360 · Tensor Core GEMM for GPT-2

How much of a faster matrix multiplication survives a full training step? This project replaces the FP32 `kernel4` forward linear layers in [Karpathy’s llm.c](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a) with four CUDA WMMA designs. V1 and V4 also run inside the GPT-2 trainer. Backpropagation and the optimiser are unchanged.

On one RTX 4070 Ti SUPER, V4 raised GPT-2 124M training throughput from **30,968 to 41,161 tokens/s (+32.91%)**. The MLP expansion layer shows how the timing boundary changes the result.

| Timed work | FP32 kernel4 | WMMA V4 | Speedup |
|---|---:|---:|---:|
| [MLP expansion with bias](results/bias.txt), FP16 inputs prepared in advance for V4 | 0.857 ms | 0.174 ms | 4.92× |
| [Same linear layer](results/layers.csv), including both FP32 → FP16 conversions | 0.898 ms | 0.221 ms | 4.07× |
| [Full training step](results/training.csv), 4,096 tokens | 132.266 ms | 99.513 ms | 1.33× |

Each row comes from a separate measurement. The speedups compare the implementations and their input precisions together. [Experiment details and raw logs](results/README.md) include the timing protocol, per-layer comparisons with cuBLAS and cuBLASLt, and numerical checks.

## Topic 1 · In-training profile

[Profiling methods, raw evidence and report section](topic1/README.md) compare the same kernel4 and V4 trainers on a separate Tesla T4. Run `python3 topic1/analyse.py` offline to rebuild the tables. Keep the T4 results separate from the RTX measurements above.

## Reproduce the results

Use Linux with GNU Make, Python 3, a CUDA toolkit with `nvcc`, cuBLAS, cuBLASLt and a compatible NVIDIA driver. The measured system used CUDA 13.4 and a 16 GB GPU. The Makefile defaults to `sm_89`. For a different Tensor Core GPU, set `ARCH` to its compute capability without the decimal point before the first build.

```bash
git clone https://github.com/KisekiSong/DD2360-Project.git
cd DD2360-Project
make verify          # Rebuild the tables in memory from the saved logs, CPU only
make -j2 all         # Build the trainer, tests and benchmarks
make small           # Six small shapes, each with and without bias
make check           # All 22 cases, including the five GPT-2 shapes
make bench           # Compare kernel4 and V1–V4 with and without bias
./build/bench        # Five layers, including cuBLAS and cuBLASLt
```

The synthetic tests and benchmarks need no model files. For training, `make data` uses curl to fetch the FP32 checkpoint, tokenizer and two TinyShakespeare splits from the [llm.c starter pack](https://huggingface.co/datasets/karpathy/llmc-starter-pack). It checks their SHA-256 hashes against the [recorded inputs](results/env.txt). Existing files are checked in place.

```bash
make data
./build/logits
./build/train_gpt2fp32cu -b 4 -t 1024 -v 20 -m 7 -s 100 -g 1 -w 4
```

Use `-w 0` for kernel4 (default), `-w 1` for V1 or `-w 4` for V4. To repeat the five training runs and benchmarks, run `bash scripts/run.sh` after preparing the data. New logs and tables go to a fresh directory under `runs/`. The [profiling script](scripts/profile.sh) runs separately and requires Nsight Compute counter access.

## Kernel design

A linear layer computes `Y = X Wᵀ + b`. The inputs are row-major `X[M,K]` and `W[N,K]`. Treating the same weight buffer as column-major `Wᵀ[K,N]` avoids a physical transpose. WMMA consumes FP16 inputs and accumulates into FP32. The bias is added once per output column after the reduction over K.

| Version | Output per block | Output per warp | Change |
|---|---:|---:|---|
| [V1](dev/cuda/wmma_16x16.cuh) | 32 × 32 | 16 × 16 | Four warps load fragments directly from global memory. |
| [V2](dev/cuda/wmma_16x16_v2.cuh) | 32 × 32 | 16 × 16 | Threads stage 16 columns of both operands in shared memory per iteration. |
| [V3](dev/cuda/wmma_16x16_v3.cuh) | 32 × 32 | 16 × 16 | Eight padding elements increase the shared-memory row stride from 16 to 24 halves. |
| [V4](dev/cuda/wmma_v4.cuh) | 128 × 128 | 64 × 32 | Eight warps share 64-wide K tiles, with 16-byte transfers and eight accumulator fragments per warp. |

Padding in V3 reduced shared-memory load bank conflicts, yet V3 still ran slower than V2. V4 increases reuse within each warp. For each 16-wide step along K, four input fragments and two weight fragments produce eight matrix multiply-accumulates. With bias enabled, each warp loads two bias fragments and reuses them across its four output row tiles.

The V4 fast path requires complete 128 × 128 × 64 tiles and aligned pointers. The [dispatcher](dev/cuda/wmma_v4.cuh) can fall back to V1 when M and N are multiples of 32 and K is a multiple of 16. It rejects unsupported shapes. The [training code](train_gpt2_fp32.cu) keeps the FP32 tensors for backward and reuses a temporary FP16 buffer for each forward linear layer.

## What the checks establish

All [22 matrix cases](results/check.txt) passed. On the first validation batch, [V4 matched V1 bit for bit](results/logits.txt) across 205,852,672 valid logits. Compared with FP32 kernel4, V4 had a relative L2 error of 0.101% and agreed on the top token at 4,085 of 4,096 positions.

With two 74-step runs per implementation, final validation loss averaged 3.476882 for kernel4 and 3.476949 for V4. These short runs measure throughput and early loss behaviour. They cannot establish long-term convergence.

## Source and licence

The project uses the [MIT licence](LICENSE). The base trainer, supporting headers in `llmc/` and `dev/cuda/common.h` come from [llm.c at f1e2ace](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a) under [Andrej Karpathy’s MIT licence](LICENSE.llm.c). This repository includes the subset needed for these experiments. Model weights and datasets are downloaded separately.
