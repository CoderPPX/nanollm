#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fmt/format.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include "kernel.hpp"

namespace nanollm::kernel {

// ============================================================================
// Host 辅助函数
// ============================================================================

constexpr std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) noexcept {
    return (a + b - 1) / b;
}

[[gnu::always_inline]] inline void check_cuda(cudaError_t err,
                                              std::string_view op) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            fmt::format("{} failed: {}", op, cudaGetErrorString(err)));
    }
}

[[gnu::always_inline]] inline void check_cuda_launch(std::string_view op) {
    check_cuda(cudaGetLastError(), op);
#ifndef NDEBUG
    check_cuda(cudaDeviceSynchronize(), op);
#endif
}

template <typename Fn>
void dispatch_float_dtype(std::uint32_t dt, Fn&& fn) {
    switch (dt) {
        case dtype::fp32:
            fn(std::type_identity<float>{});
            break;
        case dtype::fp16:
            fn(std::type_identity<__half>{});
            break;
        case dtype::bf16:
            fn(std::type_identity<__nv_bfloat16>{});
            break;
        default:
            throw std::invalid_argument(
                fmt::format("unsupported float dtype: {}", dt));
    }
}

// ============================================================================
// Device 辅助函数
// ============================================================================

template <typename T>
__device__ __forceinline__ float to_float(T v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(v);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat162float(v);
    }
}

template <typename T>
__device__ __forceinline__ T from_float(float v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half_rn(v);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (std::uint32_t offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (std::uint32_t offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ void warp_reduce_argmax(float& val,
                                                   std::int32_t& idx) {
#pragma unroll
    for (std::uint32_t offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        const std::int32_t other_idx =
            __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (other_idx >= 0 && (idx < 0 || other_val > val ||
                               (other_val == val && other_idx < idx))) {
            val = other_val;
            idx = other_idx;
        }
    }
}

// 规约结果会广播给整个 Block 内的所有线程（要求 blockDim.x 为 32 的倍数且 <=
// 1024）
__device__ __forceinline__ float block_reduce_sum(float val) {
    constexpr std::uint32_t kWarpSize = 32;
    __shared__ float s_buf[kWarpSize];

    const std::uint32_t lane = threadIdx.x & (kWarpSize - 1);
    const std::uint32_t warp = threadIdx.x / kWarpSize;
    const std::uint32_t num_warps = blockDim.x / kWarpSize;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        s_buf[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        val = (lane < num_warps) ? s_buf[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            s_buf[0] = val;
        }
    }
    __syncthreads();
    return s_buf[0];
}

template <typename T>
static __device__ __forceinline__ void cp_async_16b(
    T* smem_dst, const T* gmem_base, std::uint32_t rows, std::uint32_t cols,
    std::uint32_t r, std::uint32_t c) {
    constexpr std::uint32_t kVec = 16 / sizeof(T);
    const T* gmem_src = gmem_base + static_cast<std::size_t>(r) * cols + c;

    if (r < rows && c + kVec <= cols &&
        (reinterpret_cast<std::uintptr_t>(gmem_src) & 15u) == 0) {
        __pipeline_memcpy_async(smem_dst, gmem_src, 16);
    } else {
#pragma unroll
        for (std::uint32_t v = 0; v < kVec; ++v) {
            smem_dst[v] =
                (r < rows && c + v < cols) ? gmem_src[v] : from_float<T>(0.0f);
        }
    }
}

}  // namespace nanollm::kernel