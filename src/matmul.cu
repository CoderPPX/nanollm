#include <cuda_pipeline.h>
#include <mma.h>

#include "../include/cuda_utils.cuh"

// ============================================================================
// matmul: a[M, K] @ b[N, K]^T -> out[M, N] (Blackwell cp.async 优化版)
// ============================================================================

namespace nanollm::kernel {

// a: [1, K], b: [N, K], out = a @ b^T
template <typename T>
static __global__ void gemv_async_kernel(const T* __restrict__ a,
                                         const T* __restrict__ b,
                                         T* __restrict__ out, std::uint32_t N,
                                         std::uint32_t K) {
    constexpr std::uint32_t kWarpSize = 32;
    constexpr std::uint32_t kWarps = 4;  // 匹配 Blackwell 4 Warp Schedulers
    constexpr std::uint32_t kVec = 16 / sizeof(T);
    constexpr std::uint32_t kTileK = kWarpSize * kVec;
    constexpr std::uint32_t kStages = 2;

    alignas(16) __shared__ T s_a[kStages][kTileK];
    alignas(16) __shared__ T s_b[kStages][kWarps][kTileK];

    const std::uint32_t warp_id = threadIdx.x / kWarpSize;
    const std::uint32_t lane = threadIdx.x & (kWarpSize - 1);
    const std::uint32_t row = blockIdx.x * kWarps + warp_id;
    const std::uint32_t num_tiles = (K + kTileK - 1) / kTileK;

    auto load_stage = [&](std::uint32_t stage, std::uint32_t tile) {
        const std::uint32_t k_col = tile * kTileK + lane * kVec;
        if (warp_id == 0) {
            cp_async_16b(&s_a[stage][lane * kVec], a, 1, K, 0, k_col);
        }
        cp_async_16b(&s_b[stage][warp_id][lane * kVec], b, N, K, row, k_col);
    };

    load_stage(0, 0);
    __pipeline_commit();

    float acc = 0.0f;
    for (std::uint32_t tile = 0; tile < num_tiles; ++tile) {
        if (tile + 1 < num_tiles) {
            load_stage((tile + 1) % kStages, tile + 1);
            __pipeline_commit();
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();

        const std::uint32_t cur = tile % kStages;
#pragma unroll
        for (std::uint32_t v = 0; v < kVec; ++v) {
            acc += to_float(s_a[cur][lane * kVec + v]) *
                   to_float(s_b[cur][warp_id][lane * kVec + v]);
        }
        __syncthreads();
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0 && row < N) {
        out[row] = from_float<T>(acc);
    }
}

template <typename T>
static __global__ void gemm_simt_async_kernel(const T* __restrict__ a,
                                              const T* __restrict__ b,
                                              T* __restrict__ out,
                                              std::uint32_t M, std::uint32_t N,
                                              std::uint32_t K) {
    constexpr std::uint32_t kBM = 64;
    constexpr std::uint32_t kBN = 64;
    constexpr std::uint32_t kVec = 16 / sizeof(T);
    constexpr std::uint32_t kBK = 4 * kVec;       // fp32: 16, fp16: 32
    constexpr std::uint32_t kBKPad = kBK + kVec;  // +16B 对齐且防 Bank Conflict
    constexpr std::uint32_t kStages = 2;

    alignas(16) __shared__ T s_a[kStages][kBM][kBKPad];
    alignas(16) __shared__ T s_b[kStages][kBN][kBKPad];

    const std::uint32_t tid = threadIdx.x;  // 256 threads
    const std::uint32_t ty = tid / 16;
    const std::uint32_t tx = tid & 15u;
    const std::uint32_t m0 = blockIdx.y * kBM;
    const std::uint32_t n0 = blockIdx.x * kBN;
    const std::uint32_t load_r = tid / 4;
    const std::uint32_t load_c = (tid & 3u) * kVec;
    const std::uint32_t num_tiles = (K + kBK - 1) / kBK;

    auto load_stage = [&](std::uint32_t stage, std::uint32_t tile) {
        const std::uint32_t k_col = tile * kBK + load_c;
        cp_async_16b(&s_a[stage][load_r][load_c], a, M, K, m0 + load_r, k_col);
        cp_async_16b(&s_b[stage][load_r][load_c], b, N, K, n0 + load_r, k_col);
    };

    load_stage(0, 0);
    __pipeline_commit();

    float acc[4][4]{};

    for (std::uint32_t tile = 0; tile < num_tiles; ++tile) {
        if (tile + 1 < num_tiles) {
            load_stage((tile + 1) % kStages, tile + 1);
            __pipeline_commit();
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();

        const std::uint32_t cur = tile % kStages;
#pragma unroll
        for (std::uint32_t k = 0; k < kBK; ++k) {
            float reg_a[4];
            float reg_b[4];
#pragma unroll
            for (std::uint32_t i = 0; i < 4; ++i) {
                reg_a[i] = to_float(s_a[cur][ty * 4 + i][k]);
                reg_b[i] = to_float(s_b[cur][tx * 4 + i][k]);
            }
#pragma unroll
            for (std::uint32_t i = 0; i < 4; ++i) {
#pragma unroll
                for (std::uint32_t j = 0; j < 4; ++j) {
                    acc[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (std::uint32_t i = 0; i < 4; ++i) {
        const std::uint32_t r = m0 + ty * 4 + i;
        if (r < M) {
#pragma unroll
            for (std::uint32_t j = 0; j < 4; ++j) {
                const std::uint32_t c = n0 + tx * 4 + j;
                if (c < N) {
                    out[static_cast<std::size_t>(r) * N + c] =
                        from_float<T>(acc[i][j]);
                }
            }
        }
    }
}

static __global__ void gemm_wmma_bf16_async_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out, std::uint32_t M, std::uint32_t N,
    std::uint32_t K) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr std::uint32_t kBM = 64;
    constexpr std::uint32_t kBN = 64;
    constexpr std::uint32_t kBK = 32;
    constexpr std::uint32_t kVec = 8;             // 8 * bf16 = 16B
    constexpr std::uint32_t kBKPad = kBK + kVec;  // 40 (80B stride)
    constexpr std::uint32_t kStages = 3;

    union smem_storage {
        struct {
            alignas(16) __nv_bfloat16 s_a[kStages][kBM][kBKPad];
            alignas(16) __nv_bfloat16 s_b[kStages][kBN][kBKPad];
        } pipe;
        float epilogue[4][16 * 16];
    };
    __shared__ smem_storage smem;

    const std::uint32_t tid = threadIdx.x;  // 128 threads (4 Warps)
    const std::uint32_t warp_id = tid / 32;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t warp_m = (warp_id / 2) * 32;
    const std::uint32_t warp_n = (warp_id & 1u) * 32;
    const std::uint32_t m0 = blockIdx.y * kBM;
    const std::uint32_t n0 = blockIdx.x * kBN;
    const std::uint32_t num_tiles = (K + kBK - 1) / kBK;

    auto load_stage = [&](std::uint32_t stage, std::uint32_t tile) {
        const std::uint32_t k_base = tile * kBK;
#pragma unroll
        for (std::uint32_t step = 0; step < 2; ++step) {
            const std::uint32_t idx = tid + step * 128;
            const std::uint32_t r = idx / 4;
            const std::uint32_t c = (idx & 3u) * kVec;
            cp_async_16b(&smem.pipe.s_a[stage][r][c], a, M, K, m0 + r,
                         k_base + c);
            cp_async_16b(&smem.pipe.s_b[stage][r][c], b, N, K, n0 + r,
                         k_base + c);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (std::uint32_t i = 0; i < 2; ++i) {
#pragma unroll
        for (std::uint32_t j = 0; j < 2; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    const std::uint32_t preload =
        num_tiles < (kStages - 1) ? num_tiles : (kStages - 1);
    for (std::uint32_t t = 0; t < preload; ++t) {
        load_stage(t, t);
        __pipeline_commit();
    }

    for (std::uint32_t tile = 0; tile < num_tiles; ++tile) {
        const std::uint32_t fetch = tile + kStages - 1;
        if (fetch < num_tiles) {
            load_stage(fetch % kStages, fetch);
            __pipeline_commit();
        }

        const std::uint32_t rem = num_tiles - 1 - tile;
        if (rem >= 2) {
            __pipeline_wait_prior(2);
        } else if (rem == 1) {
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();

        const std::uint32_t cur = tile % kStages;
#pragma unroll
        for (std::uint32_t kk = 0; kk < kBK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                           wmma::row_major>
                a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                           wmma::col_major>
                b_frag[2];

#pragma unroll
            for (std::uint32_t i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(a_frag[i],
                                       &smem.pipe.s_a[cur][warp_m + i * 16][kk],
                                       kBKPad);
                wmma::load_matrix_sync(b_frag[i],
                                       &smem.pipe.s_b[cur][warp_n + i * 16][kk],
                                       kBKPad);
            }
#pragma unroll
            for (std::uint32_t i = 0; i < 2; ++i) {
#pragma unroll
                for (std::uint32_t j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    float* warp_smem = smem.epilogue[warp_id];
#pragma unroll
    for (std::uint32_t i = 0; i < 2; ++i) {
#pragma unroll
        for (std::uint32_t j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(warp_smem, acc[i][j], 16,
                                    wmma::mem_row_major);
            __syncwarp();
            for (std::uint32_t idx = lane; idx < 256; idx += 32) {
                const std::uint32_t r = m0 + warp_m + i * 16 + idx / 16;
                const std::uint32_t c = n0 + warp_n + j * 16 + (idx & 15u);
                if (r < M && c < N) {
                    out[static_cast<std::size_t>(r) * N + c] =
                        __float2bfloat16_rn(warp_smem[idx]);
                }
            }
            __syncwarp();
        }
    }
#elif defined(__CUDA_ARCH__)
#error
#endif
}

template <typename T, bool UseTensorCore, bool Inplace>
static void launch_matmul(const tensor& a, const tensor& b, tensor& out) {
    const std::uint32_t M = a.shape[0];
    const std::uint32_t K = a.shape[1];
    const std::uint32_t N = b.shape[0];

    T* dst_ptr = out.data<T>();
    if constexpr (Inplace) {
        check_cuda(cudaMallocAsync(&dst_ptr, out.size, nullptr),
                   "kernel::matmul async alloc");
    }

    if (M == 1) {
        constexpr std::uint32_t kWarps = 4;
        gemv_async_kernel<T><<<ceil_div(N, kWarps), kWarps * 32>>>(
            a.data<const T>(), b.data<const T>(), dst_ptr, N, K);
    } else if constexpr (UseTensorCore) {
        const dim3 grid(ceil_div(N, 64), ceil_div(M, 64));
        gemm_wmma_bf16_async_kernel<<<grid, 128>>>(
            a.data<const __nv_bfloat16>(), b.data<const __nv_bfloat16>(),
            dst_ptr, M, N, K);
    } else {
        const dim3 grid(ceil_div(N, 64), ceil_div(M, 64));
        gemm_simt_async_kernel<T><<<grid, 256>>>(
            a.data<const T>(), b.data<const T>(), dst_ptr, M, N, K);
    }
    check_cuda_launch("kernel::matmul");

    if constexpr (Inplace) {
        check_cuda(cudaMemcpyAsync(out.memory, dst_ptr, out.size,
                                   cudaMemcpyDeviceToDevice, nullptr),
                   "kernel::matmul async copy");
        check_cuda(cudaFreeAsync(dst_ptr, nullptr),
                   "kernel::matmul async free");
    }
}

void matmul(const tensor& a, const tensor& b, tensor& out) {
    if (a.type != b.type || a.type != out.type || a.shape[1] != b.shape[1] ||
        out.shape[0] != a.shape[0] || out.shape[1] != b.shape[0]) {
        throw std::invalid_argument(fmt::format(
            "kernel::matmul shape/type mismatch: a=[{},{}]({}), b=[{},{}]({}), "
            "out=[{},{}]({})",
            a.shape[0], a.shape[1], a.type, b.shape[0], b.shape[1], b.type,
            out.shape[0], out.shape[1], out.type));
    }
    if (out.num_elements() == 0) return;

    const bool inplace = (out.memory == a.memory) || (out.memory == b.memory);

    dispatch_float_dtype(a.type, [&](auto tag) {
        using T = typename decltype(tag)::type;
        constexpr bool kTensorCore = std::is_same_v<T, __nv_bfloat16>;
        if (inplace) {
            launch_matmul<T, kTensorCore, true>(a, b, out);
        } else {
            launch_matmul<T, kTensorCore, false>(a, b, out);
        }
    });
}

}  // namespace nanollm::kernel