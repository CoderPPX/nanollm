#pragma once

#include "tensor.hpp"

namespace nanollm::kernel {

// Requires src.size <= dst.size
void copy_d2d(const tensor& src, tensor& dst);
void copy_d2h(const tensor& src, tensor& dst);
void copy_h2d(const tensor& src, tensor& dst);

void type_cast(const tensor& src, tensor& dst);

// a: [M, K], b: [N, K], out: [M, N]  (out = a @ b^T) 自动做 gemv 优化
void matmul(const tensor& a, const tensor& b, tensor& out);

// assumes head_dim % 64 == 0
void embedding(const tensor& token_ids, const tensor& table, tensor& out);

// x / out 同 dtype（fp32|fp16|bf16），weight 必须是 fp32 的 [1, cols]
void rmsnorm(const tensor& x, const tensor& weight, tensor& out, float eps);

void rope(tensor& q, tensor& k, uint32_t start_pos, uint32_t head_dim,
          float theta);

void gqa(const tensor& q, const tensor& k_cache, const tensor& v_cache,
         tensor& out, uint32_t start_pos, uint32_t head_dim);

void swiglu(const tensor& gate, const tensor& up, tensor& out);

void add(const tensor& a, const tensor& b, tensor& out);

// idx 是 host 变量
void argmax(const tensor& logits, int32_t& idx);

// idx 是 host 变量
void sampling(const tensor& logits, std::int32_t& idx, float temperature,
              float top_p, std::uint32_t top_k);

}  // namespace nanollm::kernel