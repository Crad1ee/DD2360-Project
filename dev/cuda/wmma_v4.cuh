/*
    现在的 Block 负责 128 * 128 的输出区域，划分为 8 个 Warp
    每个 Warp 负责 64 * 32 的输出区域
        因此需要 输入矩阵X 的 64 行
           以及 权重矩阵W 的 32 行
    每个 Warp 里面有 4 * 2 个 WMMA 区域，也就是说 acc_frag[4][2]
    共享内存的尺寸是 128 * (64 + 8)，其中 8 是 padding 的大小

    由于每个 Block 负责的是 128 * 128 的区域，所以 sx 的尺寸 和 sw 的尺寸是一样的
    对于输入矩阵：其共享内存可以保存 2 块 64 * 64 的数据(大小是 128 * 64，横着切成两块)
    对于权重矩阵：其共享内存可以保存 4 块 32 * 64 的数据(大小是 128 * 64，横着切成四块，然后转置去乘)
    至于为什么分成不一样的块，主要是每个 Warp 负责的区域是矩形，不是正方形
    每个 warp 负责 64 * 32，因此权重矩阵 W 那边每个 warp 就只取 32 行
    8 个 Warp 合作完成 [128,64] × [64,128]，得到 [128,128] 的部分和

    当然这只是结果的一部分，我们要经过好几轮才能把输入矩阵在列方向上走完

*/

#pragma once
#include "wmma_16x16.cuh"
#include <climits>
#include <cstdint>

namespace dd2360 {

// 模板参数在编译期确定是否加 bias 和网格的排列方式
template<bool HasBias, bool MFirst>
static __global__ void wmma_v4(
    const __half* __restrict__ inp,
    const __half* __restrict__ weight,
    float* __restrict__ out,
    const float* __restrict__ bias,
    int N, int K
)
{
    //1. 声明 BK 和 LD
    constexpr int BK = 64;          // BK 表示一个 block 每轮处理的K 维度
    constexpr int LD = BK + 8;      // LD 表示加入 Padding 之后的实际行跨度

    //2. 声明 sx 和 sw
    __shared__ __align__(32)
    __half sx[128][LD];
    __shared__ __align__(32)
    __half sw[128][LD];

    //3. 计算 tid 和 warp
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    

    //4. 计算 baseM 和 baseN，表示当前 block 负责的 128*128 输出块在输出矩阵中的左上角坐标
    // 其中 MFirst 是一个布尔开关，用来决定 blockIdx.x 对应输出矩阵的行方向还是列方向
    const int baseM = (MFirst ? blockIdx.x : blockIdx.y) * 128;
    const int baseN = (MFirst ? blockIdx.y : blockIdx.x) * 128;

    //5. 计算 rm 和 cn
    const int rm = (warp / 4) * 64;
    const int cn = (warp % 4) * 32;

    //6. 声明 Fragment 并初始化累加器
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag[4];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::col_major> b_frag[2];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag[4][2];
    // 和之前一样，把 acc_frag[4][2] 初始化为 0.0f
    #pragma unroll
    for(int i = 0; i < 4; i++){
        #pragma unroll
        for(int j = 0; j < 2; j++){
            wmma::fill_fragment(acc_frag[i][j], 0.0f);
        }
    }

    //7. 沿 K 维度分块
    #pragma unroll 1
    for(int k = 0; k < K; k += BK){
        #pragma unroll
        // q 是当前这一轮搬运的起始 uint4 编号，因为我们要搬 4 轮才能把共享内存填满
        for(int q = 0; q < 128 * BK / 8; q += 256){
            // 计算r 和 c将 uint4 编号转换为二维坐标
            int r = (q + tid) / (BK / 8);
            int c = ((q + tid) % (BK / 8)) * 8;
            // 从 Global Memory 读取 uint4 x，计算出其起始地址 并 解引用
            // baseM + r 表示：当前元素在输入矩阵中的全局行号
            // k + c 表示：当前元素在输入矩阵中的全局列号
            // K 表示：输入矩阵的行跨度
            uint4 x = *reinterpret_cast<const uint4*>(inp + (baseM + r) * K + k + c);

            // 从 Global Memory 读取 uint4 w
            // weight 矩阵的列数也是 K，只不过 baseM 要换成 baseN
            uint4 w = *reinterpret_cast<const uint4*>(weight + (baseN + r) * K + k + c);

            // 将 x 写入 sx, 这里一次性就写了 16 Bytes
            *reinterpret_cast<uint4*>(&sx[r][c]) = x;

            // 将 w 写入 sw
            *reinterpret_cast<uint4*>(&sw[r][c]) = w;
        }
        __syncthreads();

        //9. 加载 Fragment 并计算
        #pragma unroll
        for(int s = 0; s < BK; s += WMMA_K){
            //10. 加载 4 个 A Fragment
            #pragma unroll
            for(int i = 0; i < 4; i++){
                wmma::load_matrix_sync(
                    a_frag[i], &sx[rm + i * WMMA_M][s],
                    LD
                );
            }
            //11. 加载 2 个 B Fragment
            #pragma unroll
            for(int j = 0; j < 2; j++){
                wmma::load_matrix_sync(
                    b_frag[j], &sw[cn + j * WMMA_N][s],
                    LD
                );
            }
            //12. 执行 8 次 mma_sync
            #pragma unroll
            for(int i = 0; i < 4; i++){
                #pragma unroll
                for(int j = 0; j < 2; j++){
                    wmma::mma_sync(acc_frag[i][j], a_frag[i], b_frag[j], acc_frag[i][j]);
                }
            }
        }
        // 所有 warp 读完这一轮的 sx 和 sw 后，才能覆盖它们。
        __syncthreads();
    }

    //13. 处理 bias
    if constexpr (HasBias) {
        __shared__ __align__(32)
        float tile[16][128];
        // 每行 32 个 float4。每个线程给上下两行写相同的四个偏置。
        const float4 v = *reinterpret_cast<const float4*>(
            bias + baseN + 4 * (tid % 32)
        );
        #pragma unroll
        for (int t = tid; t < 16 * 32; t += 256) {
            *reinterpret_cast<float4*>(
                &tile[t / 32][(t % 32) * 4]
            ) = v;
        }
        __syncthreads();

        // 将偏置加载成与累加器布局相同的 fragment，四个行块复用同一列块。
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> bias_frag;
            wmma::load_matrix_sync(bias_frag, &tile[0][cn + j * WMMA_N],
                                   128, wmma::mem_row_major);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int t = 0; t < bias_frag.num_elements; ++t) {
                    acc_frag[i][j].x[t] += bias_frag.x[t];
                }
            }
        }
    }

    //14. 每个 warp 将 4 × 2 个 fragment 写回自己的 64 × 32 区域。
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = baseM + rm + i * WMMA_M;
            const int col = baseN + cn + j * WMMA_N;
            wmma::store_matrix_sync(out + row * N + col, acc_frag[i][j],
                                    N, wmma::mem_row_major);
        }
    }
}

inline bool fits_v4(int M, int N, int K) {
    return M > 0 && N > 0 && K > 0 && M % 128 == 0 && N % 128 == 0 && K % 64 == 0;
}

// 两个 kernel 都用 int 计算下标。V1 还要求 M、N 是 32 的倍数，K 是 16 的倍数。
inline bool valid_v4_shape(int M, int N, int K) {
    return supported(M, N, K) && M <= INT_MAX / N && M <= INT_MAX / K && N <= INT_MAX / K;
}

// 已经准备好 FP16 输入时直接调用。V4 每个 block 用 256 个线程。
inline cudaError_t gemm_v4(const __half* x, const __half* w, float* out,
                           const float* bias, int M, int N, int K) {
    if (!valid_v4_shape(M, N, K) || !x || !w || !out ||
        (reinterpret_cast<std::uintptr_t>(out) & 31)) return cudaErrorInvalidValue;
    const auto inputs = reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w);
    const auto vectors = inputs | reinterpret_cast<std::uintptr_t>(bias);
    if (fits_v4(M, N, K) && (vectors & 15) == 0) {
        // 宽矩阵让相邻 block 优先沿 M 推进，以便复用同一组权重行。
        if (N > M) {
            dim3 grid(M / 128, N / 128);
            if (bias) wmma_v4<true, true><<<grid, 256>>>(x, w, out, bias, N, K);
            else wmma_v4<false, true><<<grid, 256>>>(x, w, out, nullptr, N, K);
        } else {
            dim3 grid(N / 128, M / 128);
            if (bias) wmma_v4<true, false><<<grid, 256>>>(x, w, out, bias, N, K);
            else wmma_v4<false, false><<<grid, 256>>>(x, w, out, nullptr, N, K);
        }
    } else {
        // V1 直接从全局内存加载 WMMA fragment，首地址必须满足 32 字节对齐。
        if (inputs & 31) return cudaErrorInvalidValue;
        wmma_16x16<<<dim3(N / BLOCK_N, M / BLOCK_M), WARPS_PER_BLOCK * 32>>>(
            x, w, out, bias, M, N, K);
    }
    return cudaGetLastError();
}

// 训练时保留 FP32 数据用于反向传播，复用调用方分配的两个 FP16 工作区。
inline cudaError_t linear_v4(float* out, const float* inp, const float* weight,
                             const float* bias, int M, int N, int K,
                             __half* inp16, __half* weight16) {
    if (!valid_v4_shape(M, N, K) || !out || !inp || !weight || !inp16 || !weight16)
        return cudaErrorInvalidValue;
    const size_t nx = static_cast<size_t>(M) * K;
    const size_t nw = static_cast<size_t>(N) * K;
    constexpr int threads = 256;
    fp32_to_fp16<<<(nx + threads - 1) / threads, threads>>>(inp16, inp, nx);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    fp32_to_fp16<<<(nw + threads - 1) / threads, threads>>>(weight16, weight, nw);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    return gemm_v4(inp16, weight16, out, bias, M, N, K);
}

} // namespace dd2360
