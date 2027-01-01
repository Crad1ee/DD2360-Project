#!/usr/bin/env bash
# Matched in-training measurements. Run in a fresh checkout from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs build
out=$(mktemp -d runs/topic1-XXXXXXXX)
echo "$out"
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
[[ "$arch" =~ ^[0-9]+$ ]]
{
    date -u
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
    nvcc --version
    nsys --version || true
    ncu --version || true
    sha256sum train_gpt2_fp32.cu dev/cuda/wmma*.cuh llmc/*.h topic1/{instrument.py,collect.sh} scripts/data.sh
} > "$out/env.txt"
cat "$out/env.txt"
awk '$2 ~ /^(dev\/cuda\/.*cuh|train_gpt2_fp32.cu)$/ {print}' results/env.txt | sha256sum -c -
bash scripts/data.sh > "$out/data.txt"
python3 topic1/instrument.py
nvcc -arch="sm_$arch" -O3 -std=c++17 --use_fast_math -lineinfo -I. -Idev/cuda build/topic1.cu -lcublas -lcublasLt -o build/topic1
sha256sum build/topic1.cu build/topic1 >> "$out/env.txt"
args=(./build/topic1 -b 4 -t 1024 -v 20 -m 7 -s 100 -g 1)
metrics=sm__inst_executed_pipe_tensor.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__shared_mem_per_block_static
for w in 0 4; do
    echo "Nsight Systems w=$w"
    base="$out/w$w"
    if TOPIC1=1 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -o "$base" "${args[@]}" -w "$w" > "$base-sys.txt" 2>&1 &&
        nsys stats --report nvtx_gpu_proj_sum,cuda_gpu_kern_sum --format csv "$base.nsys-rep" > "$base-stats.csv" 2>&1; then
        grep '^:' "$base-stats.csv" || true
        rm -f "$base.sqlite"
    else
        tail -20 "$base-sys.txt"
    fi
done
for w in 0 4; do
    echo "Nsight Compute w=$w"
    skip=0
    if [[ $w == 4 ]]; then skip=2; fi
    TOPIC1=2 ncu --nvtx --nvtx-include 'up/' --launch-count 1 --launch-skip "$skip" --metrics "$metrics" "${args[@]}" -w "$w" > "$out/w$w-ncu.txt" 2>&1 || echo 'Probe unavailable'
    tail -22 "$out/w$w-ncu.txt"
done
for tag in 0a 4a 4b 0b; do
    echo "Unprofiled run $tag"
    TOPIC1=0 "${args[@]}" -w "${tag:0:1}" > "$out/$tag.txt" 2>&1
    tail -2 "$out/$tag.txt"
done
echo "Finished $out"
