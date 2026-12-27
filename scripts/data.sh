#!/usr/bin/env bash
# Retrieve just the four binary inputs used in the training experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
base=https://huggingface.co/datasets/karpathy/llmc-starter-pack/resolve/main
mkdir -p dev/data/tinyshakespeare
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
for path in gpt2_124M.bin gpt2_tokenizer.bin dev/data/tinyshakespeare/tiny_shakespeare_{train,val}.bin; do
    hash=$(awk -v path="$path" '$2 == path { print $1 }' results/env.txt)
    [[ "$hash" =~ ^[0-9a-f]{64}$ ]]
    if [[ ! -e "$path" ]]; then
        name=$(basename "$path")
        curl -fL --retry 3 "$base/$name?download=true" -o "$tmp/$name"
        echo "$hash  $tmp/$name" | sha256sum -c -
        mv -n "$tmp/$name" "$path"
    fi
    echo "$hash  $path" | sha256sum -c -
done
