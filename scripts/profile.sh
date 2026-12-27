#!/usr/bin/env bash
# Collect the counters used in results/profile.csv. Use the same cache and clock settings.
set -euo pipefail
cd "$(dirname "$0")/.."
make build/profile
mkdir -p runs
out=$(mktemp -d runs/profile-XXXXXXXX)
echo "Writing profiles to $out"
metrics=$(tail -n +2 results/profile.csv | cut -d, -f1 | paste -sd, -)
for version in 2 4; do
    ncu -s 10 -c 5 --metrics "$metrics" --cache-control none --clock-control none \
        --page raw --csv --print-units base --log-file "$out/prof$version.csv" \
        ./build/profile "$version"
done
python3 scripts/profile_metrics.py "$out"
