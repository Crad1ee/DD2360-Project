'''Generate a separate, bounded trainer. Do not edit the team CUDA sources.'''
from pathlib import Path


def generate(src):
    def replace(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(f'Expected exactly one occurrence of {old}')
        src = src.replace(old, new)

    replace('#include <cuda_runtime.h>', '''#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <cuda_profiler_api.h>
static bool trace_active = false;
static void push_topic1(const char* label) { if (trace_active) nvtxRangePushA(label); }
static void pop_topic1() { if (trace_active) nvtxRangePop(); }''')
    replace('int last_step = step == train_num_batches;', '''int last_step = step == train_num_batches;
        if (step == limit) break; // No extra validation or generation after the requested window.''')
    replace('double total_sum_iteration_time_s = 0.0;', '''double total_sum_iteration_time_s = 0.0;
    const int kind = getenv("TOPIC1") ? atoi(getenv("TOPIC1")) : 0;
    const int warm = kind == 2 ? 1 : 5;
    const int limit = kind == 0 ? 20 : kind == 1 ? 10 : 2;
    if (kind < 0 || kind > 2 || train_num_batches != 74 || B != 4 || T != 1024 ||
        model.config.num_layers != 12 || model.config.channels != 768 ||
        model.config.padded_vocab_size != 50304 || val_num_batches != 7) return 2;
    printf("TOPIC1 kind=%d warm=%d limit=%d\\n", kind, warm, limit);''')
    replace('clock_gettime(CLOCK_MONOTONIC, &start);', '''trace_active = kind != 0 && step >= warm;
        if (kind == 1 && step == warm) cudaCheck(cudaProfilerStart());
        push_topic1("update");
        clock_gettime(CLOCK_MONOTONIC, &start);''')
    replace('clock_gettime(CLOCK_MONOTONIC, &end);', '''clock_gettime(CLOCK_MONOTONIC, &end);
        pop_topic1();
        trace_active = false;
        if (kind == 1 && step == limit - 1) cudaCheck(cudaProfilerStop());''')
    replace('total_sum_iteration_time_s / train_num_batches', 'total_sum_iteration_time_s / limit')
    for label, prefix in [('qkv','matmul_forward(scratch,'), ('proj','matmul_forward(l_attproj,'),
                          ('up','matmul_forward(l_fch,'), ('down','matmul_forward(l_fcproj,'),
                          ('head','matmul_forward(acts.output,'),
                          ('forward','gpt2_forward(&model, train_loader.'),
                          ('clear','gpt2_zero_grad(&model);'), ('backward','gpt2_backward(&model);'),
                          ('optimizer','gpt2_update(&model, learning_rate,')]:
        line, = [l for l in src.splitlines() if l.strip().startswith(prefix)]
        indent = line[:len(line) - len(line.lstrip())]
        replace(line, f'{indent}push_topic1("{label}");\n{line}\n{indent}pop_topic1();')
    return src


if __name__ == '__main__':
    Path('build').mkdir(exist_ok=True)
    Path('build/topic1.cu').write_text(generate(Path('train_gpt2_fp32.cu').read_text()))
