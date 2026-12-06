#include <cuda_pipeline.h>
#include <mma.h>

#include "../include/cuda_utils.cuh"

namespace nanollm::kernel {

// ============================================================================
// gqa (flash attention)
// ============================================================================

// 48KB 静态 shared 上限内，取最大的 2 的幂 tile（K/V 两张量 × stages）
static constexpr std::uint32_t gqa_tile_size(std::uint32_t ldm,
                                             std::uint32_t elem,
                                             std::uint32_t stages) {
    std::uint32_t t = 32;
    while (t > 1 && 2u * stages * t * ldm * elem > 48u * 1024u) t >>= 1;
    return t;
}

// wmma 16x16x16 f32 accumulator 的 lane -> (row, col) 映射，sm_80 起固定：
// 每个 lane 持有 {lane/4, lane/4+8} 两行、各 4 列
static __device__ __forceinline__ std::uint32_t frag_row(std::uint32_t lane,
                                                         std::uint32_t i) {
    return (lane >> 2) + ((i >> 1) & 1u) * 8;
}

static __device__ __forceinline__ std::uint32_t frag_col(std::uint32_t lane,
                                                         std::uint32_t i) {
    return (i >> 2) * 8 + (lane & 3u) * 2 + (i & 1u);
}

// 同 quad 的 4 个 lane 持有相同的两行，行内规约只需 quad 内交换
static __device__ __forceinline__ float quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

static __device__ __forceinline__ float quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

// 一个 warp 负责一个 query head，qv 已在寄存器。逐 key online softmax，
// m / l / acc 跨 tile 保留。k_row / v_row 可指向 global 也可指向 shared
template <typename T, std::uint32_t kLane>
static __device__ __forceinline__ void warp_flash_scan(
    const float* qv, const T* k_row, const T* v_row, std::uint32_t stride,
    std::uint32_t len, float scale, float* acc, float& m, float& l) {
    constexpr std::uint32_t kWarpSize = 32;
    const std::uint32_t lane = threadIdx.x & (kWarpSize - 1);

    for (std::uint32_t j = 0; j < len; ++j) {
        const T* kp =
            k_row + static_cast<std::size_t>(j) * stride + lane * kLane;
        const T* vp =
            v_row + static_cast<std::size_t>(j) * stride + lane * kLane;

        union {
            std::uint32_t v1;
            uint2 v2;
            uint4 v4;
            T e[kLane];
        } ku, vu;
        if constexpr (kLane * sizeof(T) == 16) {
            ku.v4 = *reinterpret_cast<const uint4*>(kp);
            vu.v4 = *reinterpret_cast<const uint4*>(vp);
        } else if constexpr (kLane * sizeof(T) == 8) {
            ku.v2 = *reinterpret_cast<const uint2*>(kp);
            vu.v2 = *reinterpret_cast<const uint2*>(vp);
        } else {
            ku.v1 = *reinterpret_cast<const std::uint32_t*>(kp);
            vu.v1 = *reinterpret_cast<const std::uint32_t*>(vp);
        }

        float dot = 0.0f;
#pragma unroll
        for (std::uint32_t e = 0; e < kLane; ++e) {
            dot += qv[e] * to_float(ku.e[e]);
        }
        // warp_reduce_sum 只在 lane 0 有效，softmax 需要全 warp 拿到同一个分数
        dot = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0) * scale;

        const float m_new = fmaxf(m, dot);
        const float alpha = expf(m - m_new);
        const float p = expf(dot - m_new);
        l = l * alpha + p;
#pragma unroll
        for (std::uint32_t e = 0; e < kLane; ++e) {
            acc[e] = acc[e] * alpha + p * to_float(vu.e[e]);
        }
        m = m_new;
    }
}

// ---------------------------------------------------------------------------
// GEMV 路径：n == 1。一个 block 一个 kv head，group 个 warp 各管一个 query
// head， 共享同一份 cp.async 载入的 K/V tile
// ---------------------------------------------------------------------------
template <typename T, std::uint32_t kLane>
static __global__ void gqa_decode_kernel(
    const T* __restrict__ q, const T* __restrict__ k_cache,
    const T* __restrict__ v_cache, T* __restrict__ out, std::uint32_t group,
    std::uint32_t kv_dim, std::uint32_t seq_len, float scale) {
    constexpr std::uint32_t kWarpSize = 32;
    constexpr std::uint32_t kHeadDim = kLane * kWarpSize;
    constexpr std::uint32_t kVec = 16 / sizeof(T);
    constexpr std::uint32_t kStages = 2;
    constexpr std::uint32_t kLdm = kHeadDim + kVec;
    constexpr std::uint32_t kTile = gqa_tile_size(kLdm, sizeof(T), kStages);

    alignas(16) __shared__ T s_k[kStages][kTile][kLdm];
    alignas(16) __shared__ T s_v[kStages][kTile][kLdm];

    const std::uint32_t warp = threadIdx.x / kWarpSize;
    const std::uint32_t lane = threadIdx.x & (kWarpSize - 1);
    const std::uint32_t kv_head = blockIdx.x;
    const std::uint32_t q_head = kv_head * group + warp;
    const T* k_base = k_cache + static_cast<std::size_t>(kv_head) * kHeadDim;
    const T* v_base = v_cache + static_cast<std::size_t>(kv_head) * kHeadDim;

    float qv[kLane];
    {
        const T* src =
            q + static_cast<std::size_t>(q_head) * kHeadDim + lane * kLane;
        union {
            std::uint32_t v1;
            uint2 v2;
            uint4 v4;
            T e[kLane];
        } u;
        if constexpr (kLane * sizeof(T) == 16) {
            u.v4 = *reinterpret_cast<const uint4*>(src);
        } else if constexpr (kLane * sizeof(T) == 8) {
            u.v2 = *reinterpret_cast<const uint2*>(src);
        } else {
            u.v1 = *reinterpret_cast<const std::uint32_t*>(src);
        }
#pragma unroll
        for (std::uint32_t e = 0; e < kLane; ++e) qv[e] = to_float(u.e[e]);
    }

    constexpr std::uint32_t kRowVec = kHeadDim / kVec;
    constexpr std::uint32_t kChunks = kTile * kRowVec;
    const std::uint32_t num_tiles = ceil_div(seq_len, kTile);

    auto load_stage = [&](std::uint32_t stage, std::uint32_t tile) {
        const std::uint32_t base = tile * kTile;
        for (std::uint32_t c = threadIdx.x; c < kChunks; c += blockDim.x) {
            const std::uint32_t r = c / kRowVec;
            const std::uint32_t cc = (c - r * kRowVec) * kVec;
            cp_async_16b(&s_k[stage][r][cc], k_base, seq_len, kv_dim, base + r,
                         cc);
            cp_async_16b(&s_v[stage][r][cc], v_base, seq_len, kv_dim, base + r,
                         cc);
        }
    };

    float acc[kLane] = {};
    float m = -INFINITY, l = 0.0f;

    load_stage(0, 0);
    __pipeline_commit();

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
        const std::uint32_t rows =
            seq_len - tile * kTile < kTile ? seq_len - tile * kTile : kTile;
        warp_flash_scan<T, kLane>(qv, &s_k[cur][0][0], &s_v[cur][0][0], kLdm,
                                  rows, scale, acc, m, l);
        __syncthreads();
    }

    T* dst = out + static_cast<std::size_t>(q_head) * kHeadDim + lane * kLane;
#pragma unroll
    for (std::uint32_t e = 0; e < kLane; ++e) {
        dst[e] = from_float<T>(acc[e] / l);
    }
}

// ---------------------------------------------------------------------------
// GEMM 路径（bf16 tensor core）：BM=32 query 行 x BN=32 key，2 warp，
// Q 常驻 wmma fragment，K/V 走 cp.async 双缓冲，S/P 不落 global
// ---------------------------------------------------------------------------
template <std::uint32_t kHeadDim>
static __global__ void gqa_flash_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache, __nv_bfloat16* __restrict__ out,
    std::uint32_t n, std::uint32_t total, std::uint32_t q_dim,
    std::uint32_t kv_dim, std::uint32_t group, std::uint32_t start_pos,
    float scale) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr std::uint32_t kBM = 32;
    constexpr std::uint32_t kBN = 32;
    constexpr std::uint32_t kStages = 2;
    constexpr std::uint32_t kVec = 8;
    constexpr std::uint32_t kLdm = kHeadDim + kVec;
    constexpr std::uint32_t kPLdm = kBN + kVec;
    constexpr std::uint32_t kDStep = kHeadDim / 16;
    constexpr std::uint32_t kNStep = kBN / 16;

    alignas(16) __shared__ __nv_bfloat16 s_q[kBM][kLdm];
    alignas(16) __shared__ __nv_bfloat16 s_k[kStages][kBN][kLdm];
    alignas(16) __shared__ __nv_bfloat16 s_v[kStages][kBN][kLdm];
    alignas(16) __shared__ __nv_bfloat16 s_p[kBM][kPLdm];

    const std::uint32_t tid = threadIdx.x;  // 64 threads, 2 warps
    const std::uint32_t warp = tid / 32;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t head = blockIdx.y;
    const std::uint32_t m0 = blockIdx.x * kBM;
    const std::uint32_t row0 = m0 + warp * 16;
    const std::uint32_t kv_head = head / group;
    const __nv_bfloat16* k_base =
        k_cache + static_cast<std::size_t>(kv_head) * kHeadDim;
    const __nv_bfloat16* v_base =
        v_cache + static_cast<std::size_t>(kv_head) * kHeadDim;

    // Q 一次性载入 shared（越界行补零），再转成常驻 fragment
    constexpr std::uint32_t kRowVec = kHeadDim / kVec;
    for (std::uint32_t c = tid; c < kBM * kRowVec; c += blockDim.x) {
        const std::uint32_t r = c / kRowVec;
        const std::uint32_t cc = (c - r * kRowVec) * kVec;
        cp_async_16b(&s_q[r][cc], q + static_cast<std::size_t>(head) * kHeadDim,
                     n, q_dim, m0 + r, cc);
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>
        q_frag[kDStep];
#pragma unroll
    for (std::uint32_t i = 0; i < kDStep; ++i) {
        wmma::load_matrix_sync(q_frag[i], &s_q[warp * 16][i * 16], kLdm);
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o[kDStep];
#pragma unroll
    for (std::uint32_t i = 0; i < kDStep; ++i) {
        wmma::fill_fragment(acc_o[i], 0.0f);
    }

    // 每个 lane 持有两行，行号 = lane/4 与 lane/4+8
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    const std::uint32_t last_row = m0 + kBM < n ? m0 + kBM : n;
    const std::uint32_t num_tiles = ceil_div(start_pos + last_row, kBN);
    constexpr std::uint32_t kChunks = kBN * kRowVec;

    auto load_stage = [&](std::uint32_t stage, std::uint32_t tile) {
        const std::uint32_t base = tile * kBN;
        for (std::uint32_t c = tid; c < kChunks; c += blockDim.x) {
            const std::uint32_t r = c / kRowVec;
            const std::uint32_t cc = (c - r * kRowVec) * kVec;
            cp_async_16b(&s_k[stage][r][cc], k_base, total, kv_dim, base + r,
                         cc);
            cp_async_16b(&s_v[stage][r][cc], v_base, total, kv_dim, base + r,
                         cc);
        }
    };

    load_stage(0, 0);
    __pipeline_commit();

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
        const std::uint32_t key0 = tile * kBN;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s[kNStep];
#pragma unroll
        for (std::uint32_t j = 0; j < kNStep; ++j) {
            wmma::fill_fragment(acc_s[j], 0.0f);
#pragma unroll
            for (std::uint32_t i = 0; i < kDStep; ++i) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                               wmma::col_major>
                    k_frag;
                wmma::load_matrix_sync(k_frag, &s_k[cur][j * 16][i * 16], kLdm);
                wmma::mma_sync(acc_s[j], q_frag[i], k_frag, acc_s[j]);
            }
        }

        // causal mask + 1/sqrt(d)，同时求本 tile 的行最大值
        float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (std::uint32_t j = 0; j < kNStep; ++j) {
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t r = frag_row(lane, i);
                const std::uint32_t grow = start_pos + row0 + r;
                const std::uint32_t gkey = key0 + j * 16 + frag_col(lane, i);
                float s = acc_s[j].x[i] * scale;
                if (gkey > grow || gkey >= total) s = -INFINITY;
                acc_s[j].x[i] = s;
                tmax[(i >> 1) & 1u] = fmaxf(tmax[(i >> 1) & 1u], s);
            }
        }

        float alpha[2], psum[2] = {0.0f, 0.0f};
#pragma unroll
        for (std::uint32_t r = 0; r < 2; ++r) {
            const float m_new = fmaxf(m[r], quad_reduce_max(tmax[r]));
            // 整行被 mask 时 m_new 仍为 -inf，直接置零避免 exp(-inf - -inf)
            alpha[r] = m_new == -INFINITY ? 0.0f : expf(m[r] - m_new);
            m[r] = m_new;
            l[r] *= alpha[r];
        }

#pragma unroll
        for (std::uint32_t j = 0; j < kNStep; ++j) {
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t r = (i >> 1) & 1u;
                const float p =
                    m[r] == -INFINITY ? 0.0f : expf(acc_s[j].x[i] - m[r]);
                acc_s[j].x[i] = p;
                psum[r] += p;
                s_p[warp * 16 + frag_row(lane, i)][j * 16 + frag_col(lane, i)] =
                    __float2bfloat16_rn(p);
            }
        }
#pragma unroll
        for (std::uint32_t r = 0; r < 2; ++r) {
            l[r] += quad_reduce_sum(psum[r]);
        }

        // O 先按 alpha 缩放，再累加 P @ V
#pragma unroll
        for (std::uint32_t d = 0; d < kDStep; ++d) {
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
                acc_o[d].x[i] *= alpha[(i >> 1) & 1u];
            }
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t d = 0; d < kDStep; ++d) {
#pragma unroll
            for (std::uint32_t j = 0; j < kNStep; ++j) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                               wmma::row_major>
                    p_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                               wmma::row_major>
                    v_frag;
                wmma::load_matrix_sync(p_frag, &s_p[warp * 16][j * 16], kPLdm);
                wmma::load_matrix_sync(v_frag, &s_v[cur][j * 16][d * 16], kLdm);
                wmma::mma_sync(acc_o[d], p_frag, v_frag, acc_o[d]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (std::uint32_t d = 0; d < kDStep; ++d) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
            const std::uint32_t r = frag_row(lane, i);
            const std::uint32_t grow = row0 + r;
            if (grow >= n) continue;
            const std::uint32_t col = d * 16 + frag_col(lane, i);
            out[static_cast<std::size_t>(grow) * q_dim +
                static_cast<std::size_t>(head) * kHeadDim + col] =
                __float2bfloat16_rn(acc_o[d].x[i] / l[(i >> 1) & 1u]);
        }
    }
#elif defined(__CUDA_ARCH__)
#error
#endif
}

// ---------------------------------------------------------------------------
// GEMM 路径（SIMT 回退）：一个 warp 一个 (query 行, head)，直接扫 global K/V
// ---------------------------------------------------------------------------
template <typename T, std::uint32_t kLane>
static __global__ void gqa_simt_kernel(
    const T* __restrict__ q, const T* __restrict__ k_cache,
    const T* __restrict__ v_cache, T* __restrict__ out,
    std::uint32_t num_q_heads, std::uint32_t group, std::uint32_t kv_dim,
    std::uint32_t n, std::uint32_t start_pos, float scale) {
    constexpr std::uint32_t kWarpSize = 32;
    constexpr std::uint32_t kWarps = 4;
    constexpr std::uint32_t kHeadDim = kLane * kWarpSize;

    const std::uint32_t warp = threadIdx.x / kWarpSize;
    const std::uint32_t lane = threadIdx.x & (kWarpSize - 1);
    const std::uint32_t gid = blockIdx.x * kWarps + warp;
    if (gid >= n * num_q_heads) return;

    const std::uint32_t row = gid / num_q_heads;
    const std::uint32_t head = gid - row * num_q_heads;
    const std::uint32_t kv_head = head / group;
    const std::uint32_t q_dim = num_q_heads * kHeadDim;

    float qv[kLane];
    {
        const T* src = q + static_cast<std::size_t>(row) * q_dim +
                       static_cast<std::size_t>(head) * kHeadDim + lane * kLane;
        union {
            std::uint32_t v1;
            uint2 v2;
            uint4 v4;
            T e[kLane];
        } u;
        if constexpr (kLane * sizeof(T) == 16) {
            u.v4 = *reinterpret_cast<const uint4*>(src);
        } else if constexpr (kLane * sizeof(T) == 8) {
            u.v2 = *reinterpret_cast<const uint2*>(src);
        } else {
            u.v1 = *reinterpret_cast<const std::uint32_t*>(src);
        }
#pragma unroll
        for (std::uint32_t e = 0; e < kLane; ++e) qv[e] = to_float(u.e[e]);
    }

    float acc[kLane] = {};
    float m = -INFINITY, l = 0.0f;
    warp_flash_scan<T, kLane>(
        qv, k_cache + static_cast<std::size_t>(kv_head) * kHeadDim,
        v_cache + static_cast<std::size_t>(kv_head) * kHeadDim, kv_dim,
        start_pos + row + 1, scale, acc, m, l);

    T* dst = out + static_cast<std::size_t>(row) * q_dim +
             static_cast<std::size_t>(head) * kHeadDim + lane * kLane;
#pragma unroll
    for (std::uint32_t e = 0; e < kLane; ++e) {
        dst[e] = from_float<T>(acc[e] / l);
    }
}

void gqa(const tensor& q, const tensor& k_cache, const tensor& v_cache,
         tensor& out, uint32_t start_pos, uint32_t head_dim) {
    const std::uint32_t n = q.shape[0];
    const std::uint32_t q_dim = q.shape[1];
    const std::uint32_t kv_dim = k_cache.shape[1];
    const std::uint32_t total = k_cache.shape[0];
    if (q.type != k_cache.type || q.type != v_cache.type ||
        q.type != out.type || v_cache.shape[0] != total ||
        v_cache.shape[1] != kv_dim || out.shape[0] != n ||
        out.shape[1] != q_dim || head_dim == 0 || q_dim % head_dim != 0 ||
        kv_dim % head_dim != 0 || start_pos + n > total) {
        throw std::invalid_argument(fmt::format(
            "kernel::gqa mismatch: q=[{},{}]({}), k=[{},{}]({}), "
            "v=[{},{}]({}), out=[{},{}]({}), head_dim={}, start_pos={}",
            q.shape[0], q.shape[1], q.type, k_cache.shape[0], k_cache.shape[1],
            k_cache.type, v_cache.shape[0], v_cache.shape[1], v_cache.type,
            out.shape[0], out.shape[1], out.type, head_dim, start_pos));
    }
    if (n == 0 || total == 0) return;

    const std::uint32_t num_q_heads = q_dim / head_dim;
    const std::uint32_t num_kv_heads = kv_dim / head_dim;
    if (num_q_heads % num_kv_heads != 0) {
        throw std::invalid_argument(
            "kernel::gqa requires num_heads % num_kv_heads == 0");
    }
    const std::uint32_t group = num_q_heads / num_kv_heads;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    dispatch_float_dtype(q.type, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const std::uint32_t bytes = dtype_size(q.type);

        if (head_dim % 32 != 0 || (head_dim * bytes) % 4 != 0 ||
            (kv_dim * bytes) % 16 != 0 || (q_dim * bytes) % 16 != 0) {
            throw std::invalid_argument(fmt::format(
                "kernel::gqa unsupported layout: head_dim={} kv_dim={} "
                "q_dim={} dtype={}",
                head_dim, kv_dim, q_dim, q.type));
        }

        // bf16 + head_dim 是 16 的倍数且寄存器装得下 -> tensor core
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            if (n > 1 && (head_dim == 64 || head_dim == 128)) {
                const dim3 grid(ceil_div(n, 32), num_q_heads);
                if (head_dim == 64) {
                    gqa_flash_bf16_kernel<64><<<grid, 64>>>(
                        q.data<const T>(), k_cache.data<const T>(),
                        v_cache.data<const T>(), out.data<T>(), n, total, q_dim,
                        kv_dim, group, start_pos, scale);
                } else {
                    gqa_flash_bf16_kernel<128><<<grid, 64>>>(
                        q.data<const T>(), k_cache.data<const T>(),
                        v_cache.data<const T>(), out.data<T>(), n, total, q_dim,
                        kv_dim, group, start_pos, scale);
                }
                check_cuda_launch("kernel::gqa flash bf16");
                return;
            }
        }

        const auto launch = [&](auto lane_tag) {
            constexpr std::uint32_t kLane = decltype(lane_tag)::value;
            if (n == 1 && group <= 32) {
                gqa_decode_kernel<T, kLane><<<num_kv_heads, 32 * group>>>(
                    q.data<const T>(), k_cache.data<const T>(),
                    v_cache.data<const T>(), out.data<T>(), group, kv_dim,
                    start_pos + 1, scale);
                check_cuda_launch("kernel::gqa decode");
            } else {
                const std::uint32_t warps = n * num_q_heads;
                gqa_simt_kernel<T, kLane><<<ceil_div(warps, 4), 128>>>(
                    q.data<const T>(), k_cache.data<const T>(),
                    v_cache.data<const T>(), out.data<T>(), num_q_heads, group,
                    kv_dim, n, start_pos, scale);
                check_cuda_launch("kernel::gqa simt");
            }
        };

        switch (head_dim / 32) {
            case 2:
                launch(std::integral_constant<std::uint32_t, 2>{});
                break;
            case 4:
                launch(std::integral_constant<std::uint32_t, 4>{});
                break;
            case 8:
                launch(std::integral_constant<std::uint32_t, 8>{});
                break;
            default:
                throw std::invalid_argument(fmt::format(
                    "kernel::gqa unsupported head_dim {}", head_dim));
        }
    });
}

}  // namespace nanollm::kernel