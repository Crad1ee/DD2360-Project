#!/usr/bin/env bash
# Repeat the recorded benchmark and training order in a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/.."
make all
for path in gpt2_124M.bin gpt2_tokenizer.bin dev/data/tinyshakespeare/tiny_shakespeare_{train,val}.bin; do
    if [[ ! -f "$path" ]]; then
        echo "Missing $path. Run make data first." >&2
        exit 1
    fi
done
mkdir -p runs
out=$(mktemp -d runs/run-XXXXXXXX)
echo "Writing results to $out"
{
    date -Is
    nvidia-smi --query-gpu=name,driver_version --format=csv
    nvcc --version
    sha256sum gpt2_124M.bin gpt2_tokenizer.bin dev/data/tinyshakespeare/tiny_shakespeare_{train,val}.bin \
        dev/cuda/wmma*.cuh train_gpt2_fp32.cu build/train_gpt2fp32cu
} > "$out/env.txt"

./build/check > "$out/check.txt"
opts=(-b 4 -t 1024 -v 20 -m 7 -s 100 -g 1)
for tag in kernel4_a v4_a v1 v4_b kernel4_b; do
    case "$tag" in
        v4_*) mode=4 ;;
        v1)   mode=1 ;;
        *)    mode=0 ;;
    esac
    echo "Training $tag"
    {
        date -Is
        nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.current.sm,memory.free,utilization.gpu --format=csv
        echo "./build/train_gpt2fp32cu ${opts[*]} -w $mode"
        ./build/train_gpt2fp32cu "${opts[@]}" -w "$mode"
    } 2>&1 | tee "$out/train_$tag.txt" | tail -n 6
done
./build/bench_wmma > "$out/gemm.txt"
./build/bench_wmma --bias > "$out/bias.txt"
./build/bench > "$out/timing.txt"
./build/logits > "$out/logits.txt"
python3 scripts/summary.py "$out" --write
echo "Saved results in $out"
