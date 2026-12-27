#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cublas_v2.h>
#include "common.h"
#include "wmma_16x16.cuh"

int main()
{
    int M = 128;
    int N = 256;
    int K = 64;
    // 尺寸检查
    if (!dd2360::supported(M, N, K)) {
        printf("Unsupported matrix dimensions\n");
        return 1;
    }
    // Handle 是 cuBLAS 的运行上下文
    // 负责管理 cuBLAS 的运行状态，每次调用 cuBLAS 都要传入这个 handle
    cublasHandle_t handle;
    cublasCheck(cublasCreate(&handle));
    std::vector<__half> h_inp(M * K);
    std::vector<__half> h_weight(N * K);
    std::vector<float> h_out(M * N);// h_ 表示是 Host，是 CPU 内存， d_ 表示是 Device，是 GPU 显存
    std::vector<float> h_bias(N);

    // FP32 数组
    std::vector<float> h_inp_fp32(M * K);
    std::vector<float> h_weight_fp32(N * K);

    // 创建一个伪随机数生成器，42 是随机种子
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 保存两次 cuBLAS 的计算结果
    std::vector<float> h_ref_half(M * N);
    std::vector<float> h_ref_fp32(M * N);

    // 简单初始化输入矩阵 X
    for(int i = 0; i < M; i++){
        for(int k = 0; k < K; k++){
            int idx = i * K + k;
            h_inp_fp32[idx] = dist(rng);
            h_inp[idx] = __float2half_rn(h_inp_fp32[idx]);
        }
    }

    // 简单初始化权重矩阵 W
    for(int j = 0; j < N; j++){
        for(int k = 0; k < K; k++){
            int idx = j * K + k;
            h_weight_fp32[idx] = dist(rng);
            h_weight[idx] = __float2half_rn(h_weight_fp32[idx]);
        }
    }

    // 初始化 bias
    for (int j = 0; j < N; j++) {
        h_bias[j] = dist(rng);
    }
    // 声明三个设备指针，然后分配显存
    __half* d_inp;
    __half* d_weight;
    float* d_out;
    float* d_bias;
    // cuBLAS 要用到的指针
    float* d_inp_fp32;
    float* d_weight_fp32;
    float* d_ref;
    // 分配显存，然后把 host 上矩阵的数据搬到 Device 上
    cudaCheck(cudaMalloc(&d_inp, M * K * sizeof(__half)));
    cudaCheck(cudaMalloc(&d_weight, N * K * sizeof(__half)));
    cudaCheck(cudaMalloc(&d_out, M * N * sizeof(float)));

    // 给 cuBLAS 的指针也分配内存
    cudaCheck(cudaMalloc(&d_inp_fp32, M * K * sizeof(float)));
    cudaCheck(cudaMalloc(&d_weight_fp32, N * K * sizeof(float)));
    cudaCheck(cudaMalloc(&d_ref, M * N * sizeof(float)));

    cudaCheck(cudaMemcpy(d_inp_fp32, h_inp_fp32.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_weight_fp32, h_weight_fp32.data(), N * K * sizeof(float), cudaMemcpyHostToDevice));

    // 给 bias 在Device 上也分配内存
    cudaCheck(cudaMalloc(&d_bias, N * sizeof(float)));
    cudaCheck(cudaMemcpy(d_bias, h_bias.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    // 与训练共用转换和 WMMA 前向路径。
    cudaCheck(dd2360::linear_forward(d_out, d_inp_fp32, d_weight_fp32, d_bias,
                                      M, N, K, d_inp, d_weight));
    cudaCheck(cudaMemcpy(h_out.data(), d_out, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    // cuBLAS 单独使用 CPU 转换的输入，以便发现 GPU 转换错误。
    cudaCheck(cudaMemcpy(d_inp, h_inp.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_weight, h_weight.data(), N * K * sizeof(__half), cudaMemcpyHostToDevice));

    // 调用 cuBLAS 接口
    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasCheck(cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_weight, CUDA_R_16F, K, // 数据其实地址   数据类型   相邻两列起始位置元素个数之差
        d_inp,    CUDA_R_16F, K,
        &beta,
        d_ref,    CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT     // 算法让 cuBLAS 自己选择
    ));

    cudaCheck(cudaMemcpy(
        h_ref_half.data(),
        d_ref,
        M * N * sizeof(float),
        cudaMemcpyDeviceToHost
    ));
    // 第二次调用，计算 FP32 时 cuBLAS 的结果
    cublasCheck(cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_weight_fp32, CUDA_R_32F, K, // 数据其实地址   数据类型   相邻两列起始位置元素个数之差
        d_inp_fp32,    CUDA_R_32F, K,
        &beta,
        d_ref,    CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F_PEDANTIC,    // 获得严格使用 FP32 的参考结果
        CUBLAS_GEMM_DEFAULT     // 算法让 cuBLAS 自己选择
    ));
    // 把第二次计算的结果拷贝回到 h_ref_fp32
    cudaCheck(cudaMemcpy(
        h_ref_fp32.data(),
        d_ref,
        M * N * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    // WMMA 在 GPU 上加 bias，cuBLAS 参考值在下方按列加 bias。
    float atol = 1e-5f;
    float rtol = 1e-5f;
    float max_abs_half = 0.0f;
    float max_abs_fp32 = 0.0f;
    int errors = 0;
    double sum_abs_fp32 = 0.0;
    double sum_sq_error = 0.0;
    double sum_sq_ref = 0.0;    
    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            float ref_half = 0.0f;
            float ref_fp32 = 0.0f;
            int idx = i * N + j;
            ref_half = h_ref_half[idx] + h_bias[j];
            ref_fp32 = h_ref_fp32[idx] + h_bias[j];

            float actual = h_out[i * N + j];
            float abs_err = std::fabs(actual - ref_half);
            // if(ref_half != h_out[i * N + j]){
            //     printf("Errors in (%d,%d), expected %.1f, got %.1f", i, j, expected, h_out[i* N + j]);
            //     errors++;
            // }
            max_abs_half = std::max(max_abs_half, std::fabs(actual - ref_half));
            max_abs_fp32 = std::max(max_abs_fp32, std::fabs(actual - ref_fp32));
            sum_abs_fp32 += std::fabs(actual - ref_fp32);
            
            double diff = static_cast<double>(actual) - ref_fp32;
            sum_sq_error += diff * diff;
            sum_sq_ref += static_cast<double>(ref_fp32) * ref_fp32;
            float tolerance = atol + rtol * std::fabs(ref_half);
            if (!std::isfinite(actual) || !std::isfinite(ref_half) || !std::isfinite(ref_fp32) || abs_err > tolerance) {
                // 打印错误信息
                if (errors < 5) {
                    printf("\nMismatch at (%d, %d)\n", i, j);
                    printf("  GPU WMMA result    : %.8f\n", actual);
                    printf("  cuBLAS FP16 reference : %.8f\n", ref_half);
                    printf("  cuBLAS FP32 reference : %.8f\n", ref_fp32);
                    printf("  Absolute error     : %.8e\n", abs_err);
                    printf("  Tolerance          : %.8e\n", tolerance);
                } 
                errors++;
            }



        }
    }
    double mae = sum_abs_fp32 / (M * N);

    printf("\n");
    printf("==================================================\n");
    printf("              WMMA GEMM Validation                \n");
    printf("==================================================\n");
    printf("Matrix dimensions    : M=%d, N=%d, K=%d\n", M, N, K);
    printf("Total elements       : %d\n", M * N);
    printf("Input precision      : FP16\n");
    printf("Accumulator precision: FP32\n");
    printf("Output precision     : FP32\n");

    printf("\n");
    printf("--------------------------------------------------\n");
    printf("WMMA vs cuBLAS (FP16 inputs, FP32 accumulation)\n");
    printf("--------------------------------------------------\n");
    printf("Absolute tolerance   : %.8e\n", atol);
    printf("Relative tolerance   : %.8e\n", rtol);
    printf("Max absolute error   : %.8e\n", max_abs_half);
    printf("Mismatched elements  : %d / %d\n", errors, M * N);

    printf("\n");
    printf("--------------------------------------------------\n");
    printf("WMMA vs cuBLAS (FP32 inputs, FP32 accumulation)\n");
    printf("--------------------------------------------------\n");
    printf("Max absolute error   : %.8e\n", max_abs_fp32);
    printf("Mean absolute error  : %.8e\n", mae);

    if (sum_sq_ref > 0.0) {
        double rel_l2 = std::sqrt(sum_sq_error / sum_sq_ref);
        printf("Relative L2 error    : %.8e\n", rel_l2);
        printf("Relative L2 error (%%): %.6f%%\n", rel_l2 * 100.0);
    } else {
        printf("Relative L2 error    : N/A\n");
    }

    printf("\n");
    printf("==================================================\n");

    if (errors == 0) {
        printf("Validation PASSED!\n");
    } else {
        printf("Validation FAILED! (%d mismatches)\n", errors);
    }

    printf("==================================================\n");
    // 释放显存
    cudaFree(d_inp);
    cudaFree(d_weight);
    cudaFree(d_out);
    cudaFree(d_bias);

    cudaCheck(cudaFree(d_inp_fp32));
    cudaCheck(cudaFree(d_weight_fp32));
    cudaCheck(cudaFree(d_ref));

    cublasCheck(cublasDestroy(handle));

    return errors == 0 ? 0 : 1;
}
