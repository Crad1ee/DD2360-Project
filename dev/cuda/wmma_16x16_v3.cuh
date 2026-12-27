#pragma once
#include "wmma_16x16.cuh"

namespace dd2360{
static __global__ void wmma_16x16_v3(
    const __half* inp,
    const __half* weight,
    float* out,
    const float* bias,
    int M, int N, int K
)
{
    // padding 和实际行跨度
    constexpr int PAD = 8;
    constexpr int SMEM_LD = WMMA_K + PAD;   // LD 就是 Leading Dimension
    //1. 声明输入 Shared Memory
    __shared__ __align__(32)
    __half inp_s[BLOCK_M][SMEM_LD];
    //2. 声明权重 Shared Memory
    __shared__ __align__(32)
    __half weight_s[BLOCK_N][SMEM_LD];

    //3. 保留之前用于 bias 的 Shared Memory
    __shared__ __align__(32) 
    float smem[WARPS_PER_BLOCK][WMMA_M * WMMA_N];
    
    //4. 计算 warp_id: 得到一个 warp 在一个 block 里面的索引
    int warp_id = threadIdx.x / warpSize;

    // lane_id: 一个线程在 warp 里面的索引
    int lane_id = threadIdx.x % warpSize;
    float* tile = smem[warp_id];

    //5. 计算 block_row, block_col
    int block_row = blockIdx.y * BLOCK_M;
    int block_col = blockIdx.x * BLOCK_N;

    int tiles_per_row = BLOCK_N / WMMA_N;

    int warp_row = warp_id / tiles_per_row;
    int warp_col = warp_id % tiles_per_row;

    //6. 计算 row, col，也就是 warp 在输出矩阵中的起始位置
    int row = block_row + warp_row * WMMA_M;
    int col = block_col + warp_col * WMMA_N;

    //7. 声明三个 Fragment
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;

    //8. 初始化 acc_frag
    wmma::fill_fragment(acc_frag, 0.0f);
    
    for(int k = 0; k < K; k += WMMA_K){
        //9. 整个 Block 合作搬运数据, 每个线程搬运 4 个输入矩阵元素和 4 个权重矩阵元素
        // blockDim.x = 一个 block 中沿x 方向的线程数量，现在x 方向上是 128 个线程，y和z 方向都是 1 个
        // 也就是说里面这层 for 循环总共 4 轮，每轮128 个线程搬运 1 个输入矩阵元素和权重矩阵元素
        // idx < 32 * 16，我们每个Shared memory 也就是这么大，只不过我们有两个
        for(int idx = threadIdx.x; idx < BLOCK_M *WMMA_K; idx+= blockDim.x){
            int local_row = idx / WMMA_K;
            int local_col = idx % WMMA_K;
            // 先确定 block 的起始位置，然后加上线程在 block 里面相对的位置
            inp_s[local_row][local_col] = inp[(block_row + local_row) * K + k + local_col];
            weight_s[local_row][local_col] = weight[(block_col + local_row) * K + k + local_col];
        }
        __syncthreads();
        //10. 每个 warp 读取共享内存，输入矩阵和权重矩阵各读出来一个 16 * 16
        wmma::load_matrix_sync(a_frag, &inp_s[warp_row * WMMA_M][0], SMEM_LD);
        wmma::load_matrix_sync(b_frag, &weight_s[warp_col * WMMA_N][0], SMEM_LD);
        //11. 每个 warp 执行矩阵乘加
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        //12. 同步
        __syncthreads();

    }
    if(bias == nullptr){
        wmma::store_matrix_sync(
            out + row * N + col,
            acc_frag, N, wmma::mem_row_major
        );
        return;
    }
    wmma::store_matrix_sync(tile, acc_frag, WMMA_N, wmma::mem_row_major);
    __syncwarp();
    // out 是一维的，因此需要一维的 index，这里要转换一下
    // 然后 lane_id 是线程在当前 warp 的编号，通过 lane_id 再除以 WMMA_N 得到其在当前 warp 的坐标

    for(int idx = lane_id; idx < WMMA_M * WMMA_N; idx += warpSize){
        // 从 lane_id 知道当前线程在 warp 里面的二维坐标，lane_id 是一维坐标
        int local_row = idx / WMMA_N;
        int local_col = idx % WMMA_N;
        // 再从 warp 里面的位置还原到 global 的位置
        // row 和 col 是warp 在输出矩阵里的起始位置
        int global_row = row + local_row;
        int global_col = col + local_col;
        // 同一轮中，32 个 lane 从 tile 连续读取 32 个 float。
        out[global_row * N + global_col] = tile[idx] + bias[global_col];
    }
}
}   // namespace dd2360