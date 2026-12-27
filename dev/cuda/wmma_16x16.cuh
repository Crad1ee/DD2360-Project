#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

namespace dd2360 {

namespace wmma = nvcuda::wmma;
constexpr int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;
constexpr int BLOCK_M = 32, BLOCK_N = 32;
constexpr int WARPS_PER_BLOCK = (BLOCK_M / WMMA_M) * (BLOCK_N / WMMA_N);

// 连续数组按一维下标转换，n 是元素个数，最后一个 Block 可能不满。
static __global__ void fp32_to_fp16(__half* dst, const float* src, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half_rn(src[idx]);
    }
}

inline bool supported(int M, int N, int K) {
    return M > 0 && N > 0 && K > 0 &&
           M % BLOCK_M == 0 && N % BLOCK_N == 0 && K % WMMA_K == 0;
}

static __global__ void wmma_16x16(const __half* inp, const __half* weight, float* out, const float* bias, int M, int N, int K)
{
    // 让每个 Warp 都有一块独立的 Shared Memory 区域
    // __align__(32) 是保证起始地址满足 WMMA 写入所需要的 32 字节对齐要求，4 表示给当前 Block 的 4 个 Warp 分别预留空间
    // 最后 [WMMA_M * WMMA_N]表示每个 Warp 存放 256 个结果
    __shared__ __align__(32) float smem[WARPS_PER_BLOCK][WMMA_M * WMMA_N];
    // 每个线程执行的时候都会去算
    int warp_id = threadIdx.x / warpSize;
    float* tile = smem[warp_id];
    int tiles_per_row = BLOCK_N / WMMA_N;
    int warp_row = warp_id / tiles_per_row;
    int warp_col = warp_id % tiles_per_row;
    int lane_id = threadIdx.x % warpSize;
    // 横向是 x，纵向是 y，行是 y方向，因此是 blockIdx.y
    // block_row 和 block_col 是表示当前 block 在输出矩阵里面的起始坐标
    // 告诉我们这个 block 在输出矩阵里面的位置
    int block_row = blockIdx.y * BLOCK_M;
    int block_col = blockIdx.x * BLOCK_N;
    // 现在有了多个 block 也就是多个 warp，所以说不同的 warp 所在的位置也不一样
    // row 和 col 是表示一个 warp 在输出矩阵里面的起始坐标
    int row = block_row + warp_row * WMMA_M;
    int col = block_col + warp_col * WMMA_N;
    // 这里是我们 WMMA 的尺寸，执行 WMMA 的次数取决于M, N, K，也就是实际上执行矩阵乘法的矩阵大小
    // 每个 Warp 负责 16 × 16 个输出。K = 32 时，每个 Warp 做两轮矩阵乘加。
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;
    // 初始化累加器
    wmma::fill_fragment(acc_frag, 0.0f);

    for(int k = 0; k < K; k += WMMA_K){
        // 加载当前的输入和权重矩阵块
        // load_matrix_sync 的第三个参数是决定原始矩阵中，两行之间相距有多远，这里一行长度为 K，所以相隔也是 K
        // 有了这个参数我们把要计算的矩阵劈开就很方便，而且读取尺寸在声明 fragment 的时候就已经确定了
        wmma::load_matrix_sync(a_frag, inp + row * K + k, K);
        // b_frag 是列优先，那没转置的时候两行之间相差 K，转置之后两列之间相差 K，没问题
        // Y[i,j] 是 X 的第 i 行和原始权重 W 的第 j 行做点积
        // 那换行的话就是 row * K，但是转置之后 row 就变成了 col，所以换成了 col * K
        wmma::load_matrix_sync(b_frag, weight + col * K + k, K);
        // 执行矩阵乘加
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }
    if (bias == nullptr) {
        wmma::store_matrix_sync(
            out + row * N + col,
            acc_frag, N, wmma::mem_row_major
        );
        return;
    }
    // 直接写 out 时，相邻两行的间距是整个输出的宽度 N。
    // 写到当前 Warp 的 16 × 16 共享内存时，间距是 WMMA_N，之后用全局列号加 bias。
    wmma::store_matrix_sync(tile, acc_frag, WMMA_N, wmma::mem_row_major);
    __syncwarp();

    for(int idx = lane_id; idx < WMMA_M * WMMA_N; idx += warpSize){
        // 从 lane_id 知道当前值在 warp 里面的哪里
        int local_row = idx / WMMA_N;
        int local_col = idx % WMMA_N;
        // 再从 warp 里面的位置还原到 global 的位置
        int global_row = row + local_row;
        int global_col = col + local_col;
        // 同一轮中，32 个 lane 从 tile 连续读取 32 个 float。
        out[global_row * N + global_col] = tile[idx] + bias[global_col];
    }
}

// 三次启动都在同一个默认流中，下一层可以复用 inp16 和 weight16。
inline cudaError_t linear_forward(float* out, const float* inp, const float* weight,
                                  const float* bias, int M, int N, int K,
                                  __half* inp16, __half* weight16) {
    if (!supported(M, N, K)) return cudaErrorInvalidValue;
    const size_t nx = static_cast<size_t>(M) * K;
    const size_t nw = static_cast<size_t>(N) * K;
    constexpr int threads = 256;

    fp32_to_fp16<<<(nx + threads - 1) / threads, threads>>>(inp16, inp, nx);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    fp32_to_fp16<<<(nw + threads - 1) / threads, threads>>>(weight16, weight, nw);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 grid(N / BLOCK_N, M / BLOCK_M);
    wmma_16x16<<<grid, WARPS_PER_BLOCK * 32>>>(inp16, weight16, out, bias, M, N, K);
    return cudaGetLastError();
}

} // namespace dd2360
