#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

#define TESTING
#include "../../train_gpt2_fp32.cu"
#undef TESTING
#include "wmma_16x16_v2.cuh"
#include "wmma_16x16_v3.cuh"
#include "wmma_v4.cuh"

int main(int argc, char** argv)
{
    const bool with_bias = argc == 2 && std::strcmp(argv[1], "--bias") == 0;
    if (argc != 1 && !with_bias) {
        std::fprintf(stderr, "Usage: %s [--bias]\n", argv[0]);
        return 2;
    }
    const int B = 4;
    const int T = 1024;
    const int C = 768;

    const int M = B * T;
    const int N = 4 * C;
    const int K = C;

    // kernel4 按 128 x 128 分块，K 每轮处理 32 个元素，没有尾块保护。
    static_assert(M % 128 == 0 && N % 128 == 0 && K % 32 == 0);
    const int warmup = 10;
    const int repeats = 100;
    const int threads = 256;

    // 把矩阵的尺寸展平，做成一个很长的向量
    const size_t nx = static_cast<size_t>(M) * K;
    const size_t nw = static_cast<size_t>(N) * K;
    const size_t ny = static_cast<size_t>(M) * N;

    // 声明并初始化权重
    std::vector<float> h_inp(nx);
    std::vector<float> h_weight(nw);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for(size_t i = 0; i < nx; i++){
        h_inp[i] = dist(rng);
    }
    for(size_t j = 0; j < nw; j++){
        h_weight[j] = dist(rng);
    }

    // FP32 输入和权重
    float* d_inp_fp32;
    float* d_weight_fp32;

    // FP16 输入和权重
    __half* d_inp_fp16;
    __half* d_weight_fp16;

    // 所有实现使用相同的输入和偏置。默认只测 GEMM，传 --bias 时加上偏置。
    float* d_bias = nullptr;
    if (with_bias) {
        std::vector<float> bias(N);
        for (auto& value : bias) value = dist(rng);
        cudaCheck(cudaMalloc(&d_bias, N * sizeof(float)));
        cudaCheck(cudaMemcpy(d_bias, bias.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    }

    // 五个 kernel 各自的输出
    float* d_out_kernel4;
    float* d_out_v1;
    float* d_out_v2;
    float* d_out_v3;
    float* d_out_v4;

    cudaCheck(cudaMalloc(&d_inp_fp32, nx * sizeof(float)));
    cudaCheck(cudaMalloc(&d_weight_fp32, nw * sizeof(float)));
    cudaCheck(cudaMalloc(&d_inp_fp16, nx * sizeof(__half)));
    cudaCheck(cudaMalloc(&d_weight_fp16, nw * sizeof(__half)));
    cudaCheck(cudaMalloc(&d_out_kernel4, ny * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out_v1, ny * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out_v2, ny * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out_v3, ny * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out_v4, ny * sizeof(float)));

    // Memcpy
    cudaCheck(cudaMemcpy(d_inp_fp32, h_inp.data(), nx * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_weight_fp32, h_weight.data(), nw * sizeof(float), cudaMemcpyHostToDevice));

    dd2360::fp32_to_fp16<<<(nx + threads - 1) / threads, threads>>>(d_inp_fp16, d_inp_fp32, nx);
    cudaCheck(cudaGetLastError());
    dd2360::fp32_to_fp16<<<(nw + threads - 1) /threads, threads>>>(d_weight_fp16, d_weight_fp32, nw);
    cudaCheck(cudaGetLastError());

    cudaCheck(cudaDeviceSynchronize());

    dim3 block_wmma(dd2360::WARPS_PER_BLOCK * 32);
    // 我们在 wmma 里面规定的是 row = blockIdx.y，所以说是 N 放在前面
    dim3 grid_wmma(N / dd2360::BLOCK_N, M / dd2360::BLOCK_M);
    dim3 block_kernel4(16, 16);
    dim3 grid_kernel4(M / 128, N / 128);

    // 预热和计时调用相同的 kernel。FP16 输入已经准备好。
    auto run_kernel4 = [&]() {
        matmul_forward_kernel4<<<grid_kernel4, block_kernel4>>>(
            d_out_kernel4, d_inp_fp32, d_weight_fp32, d_bias, K, N);
        cudaCheck(cudaGetLastError());
    };
    auto run_v1 = [&]() {
        dd2360::wmma_16x16<<<grid_wmma, block_wmma>>>(
            d_inp_fp16, d_weight_fp16, d_out_v1, d_bias, M, N, K);
        cudaCheck(cudaGetLastError());
    };

    auto run_v2 = [&]() {
        dd2360::wmma_16x16_v2<<<grid_wmma, block_wmma>>>(
            d_inp_fp16, d_weight_fp16, d_out_v2, d_bias, M, N, K);
        cudaCheck(cudaGetLastError());
    };

    auto run_v3 = [&]() {
        dd2360::wmma_16x16_v3<<<grid_wmma, block_wmma>>>(
            d_inp_fp16, d_weight_fp16, d_out_v3, d_bias, M, N, K);
        cudaCheck(cudaGetLastError());
    };

    auto run_v4 = [&]() {
        cudaCheck(dd2360::gemm_v4(d_inp_fp16, d_weight_fp16, d_out_v4, d_bias, M, N, K));
    };

    for (int i = 0; i < warmup; ++i) {
        run_kernel4();
        run_v1();
        run_v2();
        run_v3();
        run_v4();
    }
    cudaCheck(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    cudaCheck(cudaEventCreate(&start));
    cudaCheck(cudaEventCreate(&stop));

    // 同一默认流中连续执行 repeats 次，只在最后等待一次。
    auto measure_ms = [&](auto run) {
        float total_ms = 0.0f;
        cudaCheck(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i) {
            run();
        }
        cudaCheck(cudaEventRecord(stop));
        cudaCheck(cudaEventSynchronize(stop));
        cudaCheck(cudaEventElapsedTime(&total_ms, start, stop));
        return static_cast<double>(total_ms) / repeats;
    };

    // 每五轮各实现轮流排在每个位置，后五轮反向执行，平衡相邻顺序。
    enum KernelId { K4, V1, V2, V3, V4, COUNT };
    constexpr int rounds = 2 * COUNT;
    const char* names[COUNT] = {"kernel4", "V1", "V2", "V3", "V4"};
    const int offsets[COUNT] = {0, 1, 4, 2, 3};
    int order[rounds][COUNT];
    double ms[COUNT][rounds] = {};
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < COUNT; ++i) {
            const int pos = r < COUNT ? i : COUNT - 1 - i;
            const int id = (r + offsets[pos]) % COUNT;
            order[r][i] = id;
            if (id == K4) ms[K4][r] = measure_ms(run_kernel4);
            if (id == V1) ms[V1][r] = measure_ms(run_v1);
            if (id == V2) ms[V2][r] = measure_ms(run_v2);
            if (id == V3) ms[V3][r] = measure_ms(run_v3);
            if (id == V4) ms[V4][r] = measure_ms(run_v4);
        }
    }
    cudaCheck(cudaEventDestroy(start));
    cudaCheck(cudaEventDestroy(stop));

    printf("GEMM M=%d N=%d K=%d | bias=%d | cast excluded | warmup=%d repeats=%d rounds=%d\n",
           M, N, K, int(with_bias), warmup, repeats, rounds);
    printf("Round    Order                   kernel4 (ms)   V1 (ms)   V2 (ms)   V3 (ms)   V4 (ms)   K4/V4\n");
    for (int r = 0; r < rounds; ++r) {
        printf("%5d    ", r + 1);
        for (int i = 0; i < COUNT; ++i)
            printf("%s%s", i ? "/" : "", names[order[r][i]]);
        printf("   ");
        for (auto& samples : ms) printf(" %9.6f", samples[r]);
        printf("   %.4fx\n", ms[K4][r] / ms[V4][r]);
    }

    // 每轮记录单次 GEMM 的平均时间，再取各轮中位数。
    double median_ms[COUNT];
    const double flops = 2.0 * M * N * K;
    printf("\nKernel    Inputs   Median (ms)   TFLOPS   vs kernel4\n");
    for (int id = 0; id < COUNT; ++id) {
        std::sort(ms[id], ms[id] + rounds);
        median_ms[id] = (ms[id][(rounds-1)/2] + ms[id][rounds/2]) / 2.0;
        printf("%-8s  %-8s  %10.6f  %7.3f    %.4fx\n", names[id],
               id == K4 ? "FP32" : "FP16", median_ms[id],
               flops / (median_ms[id] * 1e9), median_ms[K4] / median_ms[id]);
    }
    printf("V2 speedup vs V1 = %.4fx\n", median_ms[V1] / median_ms[V2]);
    printf("V3 speedup vs V2 = %.4fx (time saved %.2f%%)\n",
           median_ms[V2] / median_ms[V3], 100.0 * (1.0 - median_ms[V3] / median_ms[V2]));
    printf("V3 speedup vs V1 = %.4fx\n", median_ms[V1] / median_ms[V3]);

    printf("V4 speedup vs V2 = %.4fx\n", median_ms[V2] / median_ms[V4]);
    printf("V4 speedup vs kernel4 = %.4fx\n", median_ms[K4] / median_ms[V4]);

    // 对相同的 FP16 输入，四个 WMMA 实现应保持相同的累加顺序及结果。
    std::vector<float> h_k4(ny), h_v1(ny), h_v2(ny), h_v3(ny), h_v4(ny);
    cudaCheck(cudaMemcpy(h_k4.data(), d_out_kernel4, ny * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(h_v1.data(), d_out_v1, ny * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(h_v2.data(), d_out_v2, ny * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(h_v3.data(), d_out_v3, ny * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(h_v4.data(), d_out_v4, ny * sizeof(float), cudaMemcpyDeviceToHost));
    double err1 = 0.0, err2 = 0.0, err3 = 0.0, err4 = 0.0, ref_sq = 0.0;
    size_t diff_v2_v1 = 0, diff_v3_v2 = 0, diff_v4_v3 = 0;
    for (size_t i = 0; i < ny; ++i) {
        const double ref = h_k4[i];
        const double diff1 = h_v1[i] - ref, diff2 = h_v2[i] - ref;
        const double diff3 = h_v3[i] - ref, diff4 = h_v4[i] - ref;
        err1 += diff1 * diff1;
        err2 += diff2 * diff2;
        err3 += diff3 * diff3;
        err4 += diff4 * diff4;
        ref_sq += ref * ref;
        if (h_v1[i] != h_v2[i]) ++diff_v2_v1;
        if (h_v2[i] != h_v3[i]) ++diff_v3_v2;
        if (h_v3[i] != h_v4[i]) ++diff_v4_v3;
    }
    const double rel1 = std::sqrt(err1 / ref_sq), rel2 = std::sqrt(err2 / ref_sq);
    const double rel3 = std::sqrt(err3 / ref_sq), rel4 = std::sqrt(err4 / ref_sq);
    printf("Relative L2 vs kernel4: V1 %.6f%%   V2 %.6f%%   V3 %.6f%%   V4 %.6f%%\n",
           100.0 * rel1, 100.0 * rel2, 100.0 * rel3, 100.0 * rel4);
    printf("V2 vs V1 mismatches: %zu / %zu\n", diff_v2_v1, ny);
    printf("V3 vs V2 mismatches: %zu / %zu\n", diff_v3_v2, ny);

    printf("V4 vs V3 mismatches: %zu / %zu\n", diff_v4_v3, ny);

    if (d_bias) cudaCheck(cudaFree(d_bias));
    cudaCheck(cudaFree(d_inp_fp32));
    cudaCheck(cudaFree(d_weight_fp32));
    cudaCheck(cudaFree(d_inp_fp16));
    cudaCheck(cudaFree(d_weight_fp16));
    cudaCheck(cudaFree(d_out_kernel4));
    cudaCheck(cudaFree(d_out_v1));
    cudaCheck(cudaFree(d_out_v2));
    cudaCheck(cudaFree(d_out_v3));
    cudaCheck(cudaFree(d_out_v4));
    return diff_v2_v1 == 0 && diff_v3_v2 == 0 && diff_v4_v3 == 0 &&
           std::isfinite(rel1) && std::isfinite(rel2) && std::isfinite(rel3) && std::isfinite(rel4) &&
           median_ms[K4] > 0 && median_ms[V1] > 0 && median_ms[V2] > 0 &&
           median_ms[V3] > 0 && median_ms[V4] > 0 ? 0 : 1;
}
