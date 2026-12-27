"""Recompute the original experiment tables from text logs. No GPU required."""
import argparse
import csv
from io import StringIO
from pathlib import Path
import re
from statistics import mean, median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(name, rows):
    """Update an explicit run directory or compare in memory with the saved table."""
    buf = StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    path = args.directory / name
    if args.write:
        path.write_text(buf.getvalue())
    else:
        require(path.read_text() == buf.getvalue(), f"{name} differs from raw logs")


def training():
    rows = [["run", "mean_ms_per_step", "tokens_per_second", "final_train", "final_val"]]
    times = {}
    for run in ("kernel4_a", "v4_a", "v1", "v4_b", "kernel4_b"):
        log = (args.directory / f"train_{run}.txt").read_text()
        steps = re.findall(r"^step\s+(\d+)/74: train loss ([\d.]+) \(([\d.]+) ms,", log, re.M)
        val = re.findall(r"^val loss ([\d.]+)", log, re.M)
        require([int(s[0]) for s in steps] == list(range(1, 75)) and len(val) == 5,
                f"{run} has incomplete training or validation data")
        ms = float(re.search(r"total average iteration time: ([\d.]+) ms", log)[1])
        require(abs(mean(float(s[2]) for s in steps) - ms) < 2e-6,
                f"{run} mean time differs from the step log")
        times[run] = ms
        rows.append([run, f"{ms:.6f}", f"{4096000/ms:.2f}", steps[-1][1], val[-1]])
    table("training.csv", rows)
    k4, v4 = (mean(times[v + s] for s in ("_a", "_b")) for v in ("kernel4", "v4"))
    print(f"Training   {k4:.3f} -> {v4:.3f} ms/step, {4096000/k4:.1f} -> "
          f"{4096000/v4:.1f} tokens/s (+{100*(k4/v4-1):.2f}%)")


def layers():
    samples, reported = {}, {}
    checks = []
    for line in (args.directory / "timing.txt").read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "raw_ms":
            samples[fields[1], fields[2]] = list(map(float, fields[3:]))
        elif fields[0] == "median_ms":
            reported[fields[1], fields[2]] = float(fields[3])
        elif fields[0] == "check":
            checks.append(fields[1])
            if fields[1] in ("V4_vs_V2", "with_cast_vs_prepared"):
                require("bitdiff=0 " in line, line)
    require(len(checks) == 30 and len(reported) == 50, "Incomplete five-layer benchmark")
    methods = ["kernel4", "V1", "V2", "V4", "cuBLAS", "cuBLASLt",
               "linear_k4", "linear_v4", "prepared_v4", "casts"]
    rows = [["layer", *[m + "_ms" for m in methods], "speedup_pure",
             "speedup_full", "v4_pct_of_lt"]]
    for layer in ("qkv", "proj", "up", "down", "head"):
        d = {}
        for method in methods:
            raw = samples[layer, method]
            t = reported[layer, method]
            require(len(raw) == (24 if layer == "up" else 12) and t > 0 and
                    abs(median(raw) - t) < 2e-8, f"Bad median for {layer} {method}")
            d[method] = t
        pure = d["kernel4"] / d["V4"]
        full = d["linear_k4"] / d["linear_v4"]
        lt = 100 * d["cuBLASLt"] / d["V4"]
        rows.append([layer, *[f"{d[m]:.8f}" for m in methods],
                     f"{pure:.4f}", f"{full:.4f}", f"{lt:.2f}"])
        print(f"{layer:8}   GEMM {pure:.3f}x, full linear {full:.3f}x, "
              f"{lt:.2f}% of cuBLASLt GEMM throughput")
    table("layers.csv", rows)


def kernels():
    rows = [["kernel", "gemm_ms", "bias_ms", "bias_tflops", "bias_speedup"]]
    data = {}
    for mode in ("gemm", "bias"):
        text = (args.directory / f"{mode}.txt").read_text()
        rounds = [s.split() for s in text.splitlines() if re.match(r"^\s+\d+\s+", s)]
        require(len(rounds) == 10 and text.count("mismatches: 0 /") == 3,
                f"Incomplete or inconsistent {mode} benchmark")
        for i, method in enumerate(("kernel4", "V1", "V2", "V3", "V4")):
            t, rate, speedup = re.search(
                rf"^{method}\s+FP\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x", text, re.M
            ).groups()
            require(abs(median(float(r[2+i]) for r in rounds) - float(t)) < 1.1e-6,
                    f"Bad {method} {mode} median")
            baseline = float(data["kernel4", mode][0]) if i else float(t)
            require(abs(baseline / float(t) - float(speedup)) < 1e-4,
                    f"Bad {method} {mode} speedup")
            rate_from_ms = 2 * 4096 * 3072 * 768 / (1e9 * float(t))
            require(abs(rate_from_ms - float(rate)) < 0.001,
                    f"Bad {method} {mode} throughput")
            data[method, mode] = (t, rate, speedup)
    for method in ("kernel4", "V1", "V2", "V3", "V4"):
        rows.append([method, data[method, "gemm"][0], *data[method, "bias"]])
    table("kernels.csv", rows)
    print(f"V4 with bias, excluding casts  {rows[-1][-1]}x")


def correctness():
    log = (args.directory / "check.txt").read_text()
    require(log.count("nonfinite=0 bitdiff_V2=0 bad=0") == 22 and
            log.count("path=v4 ") == 18 and log.count("path=fallback ") == 4,
            "Missing or failed matrix checks")
    logits = (args.directory / "logits.txt").read_text()
    require("valid_logits=205852672 nonfinite=0 V4_vs_V1_bitdiff=0\n" in logits,
            "Missing or mismatched logits")
    print("22 matrix cases passed. V4 and V1 agree on all valid logits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--write", action="store_true", help="create CSV summaries")
    args = parser.parse_args()
    correctness()
    kernels()
    layers()
    training()
