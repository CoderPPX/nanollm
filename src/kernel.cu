#include <cuda_runtime.h>
#include <fmt/format.h>

#include <random>

#include "../include/cuda_utils.cuh"

namespace nanollm::kernel {

[[gnu::always_inline]] inline static void copy_impl(const tensor& src,
                                                    tensor& dst,
                                                    cudaMemcpyKind kind,
                                                    std::string_view op) {
    if (src.type != dst.type || src.size != dst.size) {
        throw std::invalid_argument(fmt::format(
            "{} mismatch: (type={}, bytes={}) vs (type={}, bytes={})", op,
            src.type, src.size, dst.type, dst.size));
    }
    if (src.size == 0 || src.memory == dst.memory) {
        return;
    }

    check_cuda(cudaMemcpy(dst.memory, src.memory, src.size, kind), op);
}

void copy_d2h(const tensor& src, tensor& dst) {
    copy_impl(src, dst, cudaMemcpyDeviceToHost, "kernel::copy_d2h");
}

void copy_h2d(const tensor& src, tensor& dst) {
    copy_impl(src, dst, cudaMemcpyHostToDevice, "kernel::copy_h2d");
}

void copy_d2d(const tensor& src, tensor& dst) {
    copy_impl(src, dst, cudaMemcpyDeviceToDevice, "kernel::copy_d2d");
}

// ============================================================================
// type_cast
// ============================================================================

template <typename Src, typename Dst>
static __global__ void type_cast_kernel(const Src* __restrict__ src,
                                        Dst* __restrict__ dst,
                                        std::uint32_t n) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float<Dst>(to_float(src[idx]));
    }
}

void type_cast(const tensor& src, tensor& dst) {
    const std::uint32_t n = src.num_elements();
    if (n != dst.num_elements()) {
        throw std::invalid_argument(
            fmt::format("kernel::type_cast num_elements mismatch: {} vs {}", n,
                        dst.num_elements()));
    }
    if (n == 0) return;

    if (src.type == dst.type) {
        if (src.memory != dst.memory) {
            check_cuda(cudaMemcpy(dst.memory, src.memory, src.size,
                                  cudaMemcpyDeviceToDevice),
                       "kernel::type_cast memcpy");
        }
        return;
    }

    dispatch_float_dtype(src.type, [&](auto src_tag) {
        using Src = typename decltype(src_tag)::type;
        dispatch_float_dtype(dst.type, [&](auto dst_tag) {
            using Dst = typename decltype(dst_tag)::type;
            if constexpr (!std::is_same_v<Src, Dst>) {
                constexpr std::uint32_t kBlock = 256;
                type_cast_kernel<Src, Dst><<<ceil_div(n, kBlock), kBlock>>>(
                    src.data<const Src>(), dst.data<Dst>(), n);
                check_cuda(cudaGetLastError(), "kernel::type_cast");
            }
        });
    });
}

// ============================================================================
// argmax
// ============================================================================

static __device__ std::int32_t d_argmax_idx = 0;

template <typename T>
static __global__ void argmax_kernel(const T* __restrict__ logits,
                                     std::uint32_t n) {
    constexpr std::uint32_t kWarpSize = 32;
    constexpr std::uint32_t kNumWarps = 32;  // 1024 / 32

    float best_val = -INFINITY;
    std::int32_t best_idx = -1;

    for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float val = to_float(logits[i]);
        const auto cur_idx = static_cast<std::int32_t>(i);
        if (best_idx < 0 || val > best_val ||
            (val == best_val && cur_idx < best_idx)) {
            best_val = val;
            best_idx = cur_idx;
        }
    }

    warp_reduce_argmax(best_val, best_idx);

    __shared__ float s_val[kNumWarps];
    __shared__ std::int32_t s_idx[kNumWarps];

    const std::uint32_t lane = threadIdx.x & (kWarpSize - 1);
    const std::uint32_t warp = threadIdx.x / kWarpSize;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        best_val = s_val[lane];
        best_idx = s_idx[lane];
        warp_reduce_argmax(best_val, best_idx);
        if (lane == 0) {
            d_argmax_idx = best_idx;
        }
    }
}

void argmax(const tensor& logits, std::int32_t& idx) {
    const std::uint32_t n = logits.num_elements();
    if (n == 0) {
        throw std::invalid_argument("kernel::argmax empty logits");
    }

    constexpr std::uint32_t kBlock = 1024;
    dispatch_float_dtype(logits.type, [&](auto tag) {
        using T = typename decltype(tag)::type;
        argmax_kernel<T><<<1, kBlock>>>(logits.data<const T>(), n);
        check_cuda(cudaGetLastError(), "kernel::argmax");
    });

    check_cuda(cudaMemcpyFromSymbol(&idx, d_argmax_idx, sizeof(std::int32_t)),
               "kernel::argmax memcpy");
}

template <typename T>
static __global__ void add_kernel(const T* __restrict__ a,
                                  const T* __restrict__ b, T* __restrict__ out,
                                  std::uint32_t n) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = from_float<T>(to_float(a[idx]) + to_float(b[idx]));
    }
}

template <typename T>
static __global__ void add_kernel_inplace(T* __restrict__ dst,
                                          const T* __restrict__ src,
                                          std::uint32_t n) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float<T>(to_float(dst[idx]) + to_float(src[idx]));
    }
}

void add(const tensor& a, const tensor& b, tensor& out) {
    const std::uint32_t n = a.num_elements();
    if (a.type != b.type || a.type != out.type || n != b.num_elements() ||
        n != out.num_elements()) {
        throw std::invalid_argument(fmt::format(
            "kernel::add mismatch: a(type={}, n={}), b(type={}, n={}), "
            "out(type={}, n={})",
            a.type, n, b.type, b.num_elements(), out.type, out.num_elements()));
    }
    if (n == 0) return;

    constexpr std::uint32_t kBlock = 256;
    const std::uint32_t grid = ceil_div(n, kBlock);

    dispatch_float_dtype(a.type, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if (out.memory == a.memory) {
            add_kernel_inplace<T>
                <<<grid, kBlock>>>(out.data<T>(), b.data<const T>(), n);
        } else if (out.memory == b.memory) {
            add_kernel_inplace<T>
                <<<grid, kBlock>>>(out.data<T>(), a.data<const T>(), n);
        } else {
            add_kernel<T><<<grid, kBlock>>>(
                a.data<const T>(), b.data<const T>(), out.data<T>(), n);
        }
        check_cuda_launch("kernel::add");
    });
}

static __global__ void embedding_kernel(
    const std::int32_t* __restrict__ token_ids, const uint4* __restrict__ table,
    uint4* __restrict__ out, std::uint32_t vocab_size, std::uint32_t row_vec) {
    const std::uint32_t token_idx = blockIdx.x;
    const std::int32_t id = token_ids[token_idx];
    if (id < 0 || static_cast<std::uint32_t>(id) >= vocab_size) {
        return;
    }

    const uint4* src = table + static_cast<std::size_t>(id) * row_vec;
    uint4* dst = out + static_cast<std::size_t>(token_idx) * row_vec;

    for (std::uint32_t i = threadIdx.x; i < row_vec; i += blockDim.x) {
        dst[i] = src[i];
    }
}

void embedding(const tensor& token_ids, const tensor& table, tensor& out) {
    const std::uint32_t num_tokens = token_ids.num_elements();
    const std::uint32_t row_bytes = table.row_bytes();
    if (token_ids.type != dtype::int32 || table.type != out.type ||
        out.shape[0] != num_tokens || out.shape[1] != table.shape[1] ||
        row_bytes % 64 != 0) {
        throw std::invalid_argument(fmt::format(
            "kernel::embedding mismatch: ids(type={}, n={}), "
            "table=[{},{}]({}, row_bytes={}), out=[{},{}]({})",
            token_ids.type, num_tokens, table.shape[0], table.shape[1],
            table.type, row_bytes, out.shape[0], out.shape[1], out.type));
    }
    if (num_tokens == 0 || row_bytes == 0) return;

    constexpr std::uint32_t kBlock = 256;
    embedding_kernel<<<num_tokens, kBlock>>>(
        token_ids.data<const std::int32_t>(), table.data<const uint4>(),
        out.data<uint4>(), table.shape[0], row_bytes / sizeof(uint4));
    check_cuda_launch("kernel::embedding");
}

// ============================================================================
// rmsnorm
// ============================================================================

// 每个 block 处理一行。x / out 同 dtype 且允许指向同一块显存；
// gain 恒为 fp32（GGUF 里 norm 权重就是 f32，不需要也不应该降精度）
template <typename T>
static __global__ void rmsnorm_kernel(const uint4* x,
                                      const float* __restrict__ w, uint4* out,
                                      std::uint32_t vec_cols, float eps) {
    constexpr std::uint32_t kVec = 16 / sizeof(T);
    const std::uint32_t base = blockIdx.x * vec_cols;

    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < vec_cols; i += blockDim.x) {
        union {
            uint4 raw;
            T e[kVec];
        } v;
        v.raw = x[base + i];
#pragma unroll
        for (std::uint32_t j = 0; j < kVec; ++j) {
            const float f = to_float(v.e[j]);
            ss += f * f;
        }
    }

    const float inv = rsqrtf(
        block_reduce_sum(ss) / static_cast<float>(vec_cols * kVec) + eps);

    // 第二趟重新载入 x：命中 L1，且每个下标只被同一线程读一次写一次，
    // 因此 x 与 out 重合也安全
    for (std::uint32_t i = threadIdx.x; i < vec_cols; i += blockDim.x) {
        union {
            uint4 raw;
            T e[kVec];
        } xv, ov;
        xv.raw = x[base + i];

        const std::uint32_t col0 = i * kVec;
#pragma unroll
        for (std::uint32_t j = 0; j < kVec; ++j) {
            ov.e[j] = from_float<T>(to_float(xv.e[j]) * inv * w[col0 + j]);
        }
        out[base + i] = ov.raw;
    }
}

void rmsnorm(const tensor& x, const tensor& weight, tensor& out, float eps) {
    const std::uint32_t rows = x.shape[0];
    const std::uint32_t cols = x.shape[1];
    if (weight.shape[0] != 1 || weight.shape[1] != cols ||
        weight.type != dtype::fp32 || out.shape[0] != rows ||
        out.shape[1] != cols || x.type != out.type) {
        throw std::invalid_argument(fmt::format(
            "kernel::rmsnorm mismatch: x=[{},{}]({}), w=[{},{}]({}), "
            "out=[{},{}]({})  (weight 需为 fp32)",
            x.shape[0], x.shape[1], x.type, weight.shape[0], weight.shape[1],
            weight.type, out.shape[0], out.shape[1], out.type));
    }
    if (rows == 0 || cols == 0) return;

    dispatch_float_dtype(x.type, [&](auto tag) {
        using T = typename decltype(tag)::type;
        constexpr std::uint32_t kVec = 16 / sizeof(T);

        // 行首必须 16 字节对齐，等价于 row_bytes % 16 == 0
        if (cols % kVec != 0) {
            throw std::invalid_argument(fmt::format(
                "kernel::rmsnorm requires cols % {} == 0, got {}", kVec, cols));
        }

        const std::uint32_t vec_cols = cols / kVec;

        // block_reduce_sum 要求 blockDim.x 是 warp 宽度的整数倍
        constexpr std::uint32_t kWarpSize = 32;
        constexpr std::uint32_t kBlockMax = 256;
        std::uint32_t block = ceil_div(vec_cols, kWarpSize) * kWarpSize;
        if (block > kBlockMax) block = kBlockMax;

        rmsnorm_kernel<T><<<rows, block>>>(x.data<const uint4>(),
                                           weight.data<const float>(),
                                           out.data<uint4>(), vec_cols, eps);
        check_cuda_launch("kernel::rmsnorm");
    });
}

// ============================================================================
// rope
// ============================================================================

// 每个 block 处理一个 token 行；blockIdx.y 选 q 还是 k，就地改写
template <typename T>
static __global__ void rope_kernel(uint4* __restrict__ q, uint4* __restrict__ k,
                                   std::uint32_t pairs_q, std::uint32_t pairs_k,
                                   std::uint32_t pair_vec, float freq_scale,
                                   std::uint32_t start_pos) {
    constexpr std::uint32_t kVec = 16 / sizeof(T);

    const bool use_k = blockIdx.y != 0;
    const std::uint32_t pairs = use_k ? pairs_k : pairs_q;
    uint4* row =
        (use_k ? k : q) + static_cast<std::size_t>(blockIdx.x) * pairs * 2;
    const float pos = static_cast<float>(start_pos + blockIdx.x);

    for (std::uint32_t t = threadIdx.x; t < pairs; t += blockDim.x) {
        const std::uint32_t h = t / pair_vec;
        const std::uint32_t j = t - h * pair_vec;
        // 同一个线程独占前后半各一份，读写互不干扰，无需同步
        const std::uint32_t v1 = h * pair_vec * 2 + j;
        const std::uint32_t v2 = v1 + pair_vec;

        union {
            uint4 raw;
            T e[kVec];
        } a, b, oa, ob;
        a.raw = row[v1];
        b.raw = row[v2];

#pragma unroll
        for (std::uint32_t e = 0; e < kVec; ++e) {
            const std::uint32_t d = j * kVec + e;
            float s, c;
            sincosf(pos * exp2f(freq_scale * static_cast<float>(d)), &s, &c);

            const float x1 = to_float(a.e[e]);
            const float x2 = to_float(b.e[e]);
            oa.e[e] = from_float<T>(x1 * c - x2 * s);
            ob.e[e] = from_float<T>(x2 * c + x1 * s);
        }

        row[v1] = oa.raw;
        row[v2] = ob.raw;
    }
}

void rope(tensor& q, tensor& k, uint32_t start_pos, uint32_t head_dim,
          float theta) {
    const std::uint32_t rows = q.shape[0];
    if (rows != k.shape[0] || q.type != k.type || head_dim == 0 ||
        q.shape[1] % head_dim != 0 || k.shape[1] % head_dim != 0) {
        throw std::invalid_argument(fmt::format(
            "kernel::rope mismatch: q=[{},{}]({}), k=[{},{}]({}), head_dim={}",
            q.shape[0], q.shape[1], q.type, k.shape[0], k.shape[1], k.type,
            head_dim));
    }
    if (rows == 0) return;

    dispatch_float_dtype(q.type, [&](auto tag) {
        using T = typename decltype(tag)::type;
        constexpr std::uint32_t kVec = 16 / sizeof(T);

        // head_dim 的半区必须是 kVec 的整数倍，同时保证行首 16 字节对齐
        if (head_dim % (2 * kVec) != 0 || theta <= 1.0f) {
            throw std::invalid_argument(fmt::format(
                "kernel::rope requires head_dim % {} == 0 and theta > 1, got "
                "head_dim={} theta={}",
                2 * kVec, head_dim, theta));
        }

        const std::uint32_t pair_vec = head_dim / (2 * kVec);
        const std::uint32_t pairs_q = (q.shape[1] / head_dim) * pair_vec;
        const std::uint32_t pairs_k = (k.shape[1] / head_dim) * pair_vec;

        // theta^(-2d/head_dim) = 2^(freq_scale * d)
        const float freq_scale =
            -2.0f / static_cast<float>(head_dim) * log2f(theta);

        std::uint32_t block = ceil_div(pairs_q, 32) * 32;
        if (block > 256) block = 256;

        rope_kernel<T><<<dim3(rows, 2), block>>>(
            q.data<uint4>(), k.data<uint4>(), pairs_q, pairs_k, pair_vec,
            freq_scale, start_pos);
        check_cuda_launch("kernel::rope");
    });
}

// ============================================================================
// swiglu
// ============================================================================

template <typename T>
static __global__ void swiglu_kernel(const uint4* gate, const uint4* up,
                                     uint4* out, std::uint32_t vec_n) {
    constexpr std::uint32_t kVec = 16 / sizeof(T);
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vec_n) return;

    union {
        uint4 raw;
        T e[kVec];
    } g, u, o;
    g.raw = gate[i];
    u.raw = up[i];
#pragma unroll
    for (std::uint32_t j = 0; j < kVec; ++j) {
        const float x = to_float(g.e[j]);
        o.e[j] =
            from_float<T>(__fdividef(x, 1.0f + __expf(-x)) * to_float(u.e[j]));
    }
    out[i] = o.raw;
}

void swiglu(const tensor& gate, const tensor& up, tensor& out) {
    const std::uint32_t n = gate.num_elements();
    if (up.shape[0] != gate.shape[0] || up.shape[1] != gate.shape[1] ||
        out.shape[0] != gate.shape[0] || out.shape[1] != gate.shape[1] ||
        gate.type != up.type || gate.type != out.type) {
        throw std::invalid_argument(fmt::format(
            "kernel::swiglu mismatch: gate=[{},{}]({}), up=[{},{}]({}), "
            "out=[{},{}]({})",
            gate.shape[0], gate.shape[1], gate.type, up.shape[0], up.shape[1],
            up.type, out.shape[0], out.shape[1], out.type));
    }
    if (n == 0) return;

    constexpr std::uint32_t kBlock = 256;
    dispatch_float_dtype(gate.type, [&](auto tag) {
        using T = typename decltype(tag)::type;

        // 与 embedding 同样的前提：行内按 uint4 切分，行首由 allocator 保证对齐
        if (gate.row_bytes() % 16 != 0) {
            throw std::invalid_argument(fmt::format(
                "kernel::swiglu requires row_bytes % 16 == 0, got {}",
                gate.row_bytes()));
        }

        const std::uint32_t vec_n = n * dtype_size(gate.type) / 16;
        swiglu_kernel<T><<<ceil_div(vec_n, kBlock), kBlock>>>(
            gate.data<const uint4>(), up.data<const uint4>(), out.data<uint4>(),
            vec_n);
        check_cuda_launch("kernel::swiglu");
    });
}

static void copy_logits_to_host(const tensor& logits, std::vector<float>& out) {
    const std::uint32_t n = logits.num_elements();
    out.resize(n);

    if (logits.type == dtype::fp32) {
        check_cuda(cudaMemcpy(out.data(), logits.memory, logits.size,
                              cudaMemcpyDeviceToHost),
                   "kernel::sampling memcpy");
        return;
    }

    if (logits.type == dtype::fp16) {
        thread_local std::vector<__half> tmp;
        tmp.resize(n);
        check_cuda(cudaMemcpy(tmp.data(), logits.memory, logits.size,
                              cudaMemcpyDeviceToHost),
                   "kernel::sampling memcpy");
        for (std::uint32_t i = 0; i < n; ++i) {
            out[i] = __half2float(tmp[i]);
        }
    } else if (logits.type == dtype::bf16) {
        thread_local std::vector<__nv_bfloat16> tmp;
        tmp.resize(n);
        check_cuda(cudaMemcpy(tmp.data(), logits.memory, logits.size,
                              cudaMemcpyDeviceToHost),
                   "kernel::sampling memcpy");
        for (std::uint32_t i = 0; i < n; ++i) {
            out[i] = __bfloat162float(tmp[i]);
        }
    } else {
        throw std::invalid_argument(
            fmt::format("kernel::sampling unsupported dtype: {}", logits.type));
    }
}

// temperature <= 0 或 top_k == 1 时自动退化为 GPU argmax
void sampling(const tensor& logits, std::int32_t& idx, float temperature,
              float top_p, std::uint32_t top_k) {
    const std::uint32_t n = logits.num_elements();
    if (n == 0) {
        throw std::invalid_argument("kernel::sampling empty logits");
    }

    if (temperature <= 0.0f || top_k == 1) {
        argmax(logits, idx);
        return;
    }

    struct sample_candidate {
        std::int32_t id;
        float logit;
    };

    thread_local std::vector<float> host_logits;
    thread_local std::vector<sample_candidate> candidates;
    thread_local std::mt19937 rng{std::random_device{}()};

    copy_logits_to_host(logits, host_logits);

    // 1. 温度缩放并组装候选列表
    candidates.resize(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        candidates[i] = {static_cast<std::int32_t>(i), host_logits[i]};
    }
    auto desc_by_logit = [](const sample_candidate& a,
                            const sample_candidate& b) {
        if (std::isnan(a.logit)) return false;
        if (std::isnan(b.logit)) return true;
        return a.logit > b.logit;
    };

    // 2. Top-K 截断（O(V) 线性选择）
    if (top_k > 0 && top_k < n) {
        std::nth_element(candidates.begin(), candidates.begin() + top_k,
                         candidates.end(), desc_by_logit);
        candidates.resize(top_k);
    }

    // 3. 若启用 Top-P，按概率降序排列；否则只找最大值即可
    const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
    float max_logit = candidates[0].logit;
    if (use_top_p) {
        std::sort(candidates.begin(), candidates.end(), desc_by_logit);
        max_logit = candidates[0].logit;
    } else {
        for (const auto& c : candidates) {
            max_logit = std::max(max_logit, c.logit);
        }
    }

    // 4. Softmax（原地复用 logit 字段存放概率权重）
    const float inv_temp = 1.0f / temperature;
    float sum_prob = 0.0f;
    for (auto& c : candidates) {
        c.logit = std::isnan(c.logit)
                      ? 0.0f
                      : std::exp((c.logit - max_logit) * inv_temp);
        sum_prob += c.logit;
    }
    if (!(sum_prob > 0.0f)) {
        idx = candidates.front().id;
        return;
    }

    // 5. Top-P 核截断（至少保留概率最高的 1 个 token）
    if (use_top_p) {
        const float cutoff = top_p * sum_prob;
        float cumsum = 0.0f;
        std::size_t keep = 0;
        for (const auto& c : candidates) {
            cumsum += c.logit;
            ++keep;
            if (cumsum >= cutoff) break;
        }
        candidates.resize(keep);
        sum_prob = cumsum;
    }

    // 6. 按分布随机抽样
    std::uniform_real_distribution<float> dist(0.0f, sum_prob);
    const float target = dist(rng);
    float acc = 0.0f;
    idx = candidates.back().id;
    for (const auto& c : candidates) {
        acc += c.logit;
        if (acc >= target) {
            idx = c.id;
            return;
        }
    }
}

}  // namespace nanollm::kernel