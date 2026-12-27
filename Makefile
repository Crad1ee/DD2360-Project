NVCC ?= nvcc
ARCH ?= 89
CUDAFLAGS := -O3 -std=c++17 --use_fast_math -lineinfo -arch=sm_$(ARCH) -I. -Idev/cuda
LIBS := -lcublas -lcublasLt -lnvidia-ml
HEADERS := $(wildcard dev/cuda/*.cuh llmc/*.h)
BIN := build/check build/bench_wmma build/bench build/train_gpt2fp32cu \
       build/logits build/profile build/wmma_16x16

.PHONY: all check small bench data verify
all: $(BIN)

build:
	mkdir -p $@

build/bench_wmma: dev/cuda/bench_wmma.cu train_gpt2_fp32.cu $(HEADERS) | build
	$(NVCC) $(CUDAFLAGS) $< $(LIBS) -o $@

build/wmma_16x16: dev/cuda/wmma_16x16.cu dev/cuda/common.h $(HEADERS) | build
	$(NVCC) $(CUDAFLAGS) $< $(LIBS) -o $@

build/train_gpt2fp32cu: train_gpt2_fp32.cu $(HEADERS) | build
	$(NVCC) $(CUDAFLAGS) $< $(LIBS) -o $@

build/bench build/logits: train_gpt2_fp32.cu
build/%: experiments/%.cu $(HEADERS) | build
	$(NVCC) $(CUDAFLAGS) $< $(LIBS) -o $@

small: build/check
	./build/check --small

check: build/check
	./build/check

bench: build/bench_wmma
	./build/bench_wmma
	./build/bench_wmma --bias

data:
	bash scripts/data.sh

verify:
	python3 scripts/summary.py results
