#include "../../include/models/model_qwen3.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../../include/kernel.hpp"

namespace nanollm {

namespace {

[[gnu::always_inline]] inline dtype to_engine_dtype(ggml_type type) {
    switch (type) {
        case ggml_type::f32:
            return dtype::fp32;
        case ggml_type::f16:
            return dtype::fp16;
        case ggml_type::bf16:
            return dtype::bf16;
        default:
            throw std::runtime_error("unsupported ggml_type");
    }
}

[[gnu::always_inline]] inline void alloc_tensor(allocator& alloc, tensor& dst,
                                                std::uint32_t rows,
                                                std::uint32_t cols,
                                                std::uint32_t dt) {
    dst = make_tensor(nullptr, rows, cols, dt);
    alloc.alloc(dst);
}

}  // namespace

// ============================================================================
// model_qwen3
// ============================================================================

model_qwen3::model_qwen3(const gguf_loader& loader) : model(k_chat_template) {
    if (loader.get_meta<std::string_view>("general.architecture") != "qwen3") {
        throw std::runtime_error("expected architecture 'qwen3'");
    }

    config_.num_layers = loader.get_meta<std::uint32_t>("qwen3.block_count");
    config_.hidden_size =
        loader.get_meta<std::uint32_t>("qwen3.embedding_length");
    config_.intermediate_size =
        loader.get_meta<std::uint32_t>("qwen3.feed_forward_length");
    config_.num_heads =
        loader.get_meta<std::uint32_t>("qwen3.attention.head_count");
    config_.num_kv_heads = loader.get_meta_or<std::uint32_t>(
        "qwen3.attention.head_count_kv", config_.num_heads);
    config_.head_dim = loader.get_meta_or<std::uint32_t>(
        "qwen3.attention.key_length", config_.hidden_size / config_.num_heads);
    config_.rms_norm_eps =
        loader.get_meta<float>("qwen3.attention.layer_norm_rms_epsilon");
    config_.rope_theta =
        loader.get_meta_or<float>("qwen3.rope.freq_base", 1000000.0f);
    config_.rope_theta = loader.get_meta<float>("qwen3.rope.freq_base");

    max_position_embeddings_ =
        loader.get_meta<std::uint32_t>("qwen3.context_length");

    const auto& embd_info = loader.get_tensor_info("token_embd.weight");
    vocab_size_ = static_cast<std::uint32_t>(embd_info.shape[1]);
    config_.tie_word_embeddings = !loader.has_tensor("output.weight");

    const std::uint32_t q_dim = config_.num_heads * config_.head_dim;
    const std::uint32_t kv_dim = config_.num_kv_heads * config_.head_dim;

    // 1. 登记权重显存
    auto reserve_weight = [&](tensor& dst, std::string_view name,
                              std::uint32_t rows, std::uint32_t cols) {
        const auto& info = loader.get_tensor_info(name);
        alloc_tensor(weight_alloc_, dst, rows, cols,
                     to_engine_dtype(info.type));
    };

    reserve_weight(weights_.token_embd, "token_embd.weight", vocab_size_,
                   config_.hidden_size);

    weights_.layers.resize(config_.num_layers);
    for (std::uint32_t i = 0; i < config_.num_layers; ++i) {
        auto& lw = weights_.layers[i];
        const std::string p = fmt::format("blk.{}", i);

        reserve_weight(lw.attn_norm, p + ".attn_norm.weight", 1,
                       config_.hidden_size);
        reserve_weight(lw.q_proj, p + ".attn_q.weight", q_dim,
                       config_.hidden_size);
        reserve_weight(lw.k_proj, p + ".attn_k.weight", kv_dim,
                       config_.hidden_size);
        reserve_weight(lw.v_proj, p + ".attn_v.weight", kv_dim,
                       config_.hidden_size);
        reserve_weight(lw.q_norm, p + ".attn_q_norm.weight", 1,
                       config_.head_dim);
        reserve_weight(lw.k_norm, p + ".attn_k_norm.weight", 1,
                       config_.head_dim);
        reserve_weight(lw.o_proj, p + ".attn_output.weight",
                       config_.hidden_size, q_dim);

        reserve_weight(lw.ffn_norm, p + ".ffn_norm.weight", 1,
                       config_.hidden_size);
        reserve_weight(lw.gate_proj, p + ".ffn_gate.weight",
                       config_.intermediate_size, config_.hidden_size);
        reserve_weight(lw.up_proj, p + ".ffn_up.weight",
                       config_.intermediate_size, config_.hidden_size);
        reserve_weight(lw.down_proj, p + ".ffn_down.weight",
                       config_.hidden_size, config_.intermediate_size);
    }

    reserve_weight(weights_.output_norm, "output_norm.weight", 1,
                   config_.hidden_size);
    if (!config_.tie_word_embeddings) {
        reserve_weight(weights_.lm_head, "output.weight", vocab_size_,
                       config_.hidden_size);
    }

    weight_alloc_.commit();

    // 2. 加载权重到 GPU
    loader.load_tensor_cuda("token_embd.weight", weights_.token_embd);

    for (std::uint32_t i = 0; i < config_.num_layers; ++i) {
        auto& lw = weights_.layers[i];
        const std::string p = fmt::format("blk.{}", i);

        loader.load_tensor_cuda(p + ".attn_norm.weight", lw.attn_norm);
        loader.load_tensor_cuda(p + ".attn_q.weight", lw.q_proj);
        loader.load_tensor_cuda(p + ".attn_k.weight", lw.k_proj);
        loader.load_tensor_cuda(p + ".attn_v.weight", lw.v_proj);
        loader.load_tensor_cuda(p + ".attn_q_norm.weight", lw.q_norm);
        loader.load_tensor_cuda(p + ".attn_k_norm.weight", lw.k_norm);
        loader.load_tensor_cuda(p + ".attn_output.weight", lw.o_proj);

        loader.load_tensor_cuda(p + ".ffn_norm.weight", lw.ffn_norm);
        loader.load_tensor_cuda(p + ".ffn_gate.weight", lw.gate_proj);
        loader.load_tensor_cuda(p + ".ffn_up.weight", lw.up_proj);
        loader.load_tensor_cuda(p + ".ffn_down.weight", lw.down_proj);
    }

    loader.load_tensor_cuda("output_norm.weight", weights_.output_norm);

    if (config_.tie_word_embeddings) {
        weights_.lm_head = weights_.token_embd;
    } else {
        loader.load_tensor_cuda("output.weight", weights_.lm_head);
    }
}

// ============================================================================
// model_qwen3::state_t
// ============================================================================

model_qwen3::state_t::state_t(const model_qwen3& m,
                              std::uint32_t context_size) {
    const std::uint32_t dt = m.weights_.token_embd.type;
    const std::uint32_t kv_dim = m.config_.num_kv_heads * m.config_.head_dim;

    k_cache_.resize(m.config_.num_layers);
    v_cache_.resize(m.config_.num_layers);

    for (std::uint32_t i = 0; i < m.config_.num_layers; ++i) {
        alloc_tensor(alloc_, k_cache_[i], context_size, kv_dim, dt);
        alloc_tensor(alloc_, v_cache_[i], context_size, kv_dim, dt);
    }

    alloc_.commit();
}

void model_qwen3::state_t::reset() {
    // 历史长度归零后下次前向会从头覆写，无需清零显存
}

// ============================================================================
// compute_graph<model_qwen3>
// ============================================================================

compute_graph<model_qwen3>::compute_graph(const model_qwen3& m,
                                          std::uint32_t context_size)
    : max_context_size_(context_size) {
    const auto& cfg = m.config_;
    const std::uint32_t dt = m.weights_.token_embd.type;
    const std::uint32_t q_dim = cfg.num_heads * cfg.head_dim;
    const std::uint32_t wide_cols = std::max(q_dim, cfg.intermediate_size);

    alloc_tensor(act_alloc_, token_ids_, 1, context_size, dtype::int32);
    alloc_tensor(act_alloc_, x_, context_size, cfg.hidden_size, dt);
    alloc_tensor(act_alloc_, norm_, context_size, cfg.hidden_size, dt);
    alloc_tensor(act_alloc_, buf_a_, context_size, wide_cols, dt);
    alloc_tensor(act_alloc_, buf_b_, context_size, wide_cols, dt);
    alloc_tensor(act_alloc_, logits_, 1, m.vocab_size(), dt);

    act_alloc_.commit();

    q_ = make_tensor(buf_a_.memory, context_size, q_dim, dt);
    attn_out_ = make_tensor(buf_b_.memory, context_size, q_dim, dt);
    o_out_ = norm_;

    gate_ = make_tensor(buf_a_.memory, context_size, cfg.intermediate_size, dt);
    up_ = make_tensor(buf_b_.memory, context_size, cfg.intermediate_size, dt);
    down_out_ = norm_;
}

tensor compute_graph<model_qwen3>::forward(const model_qwen3& m,
                                           model_qwen3::state_t& state,
                                           std::span<const std::int32_t> tokens,
                                           std::uint32_t start_pos) {
    const auto& cfg = m.config_;
    const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
    if (n == 0 || start_pos > max_context_size_ ||
        n > max_context_size_ - start_pos) {
        throw std::out_of_range(
            "compute_graph::forward token range exceeds context_size");
    }
    const std::uint32_t total = start_pos + n;

    tensor tok = token_ids_.slice_cols(0, n);
    kernel::copy_h2d(make_tensor(const_cast<std::int32_t*>(tokens.data()), 1, n,
                                 dtype::int32),
                     tok);

    tensor x = x_.slice_rows(0, n);
    tensor norm = norm_.slice_rows(0, n);
    tensor q = q_.slice_rows(0, n);
    tensor attn_out = attn_out_.slice_rows(0, n);
    tensor o_out = o_out_.slice_rows(0, n);
    tensor gate = gate_.slice_rows(0, n);
    tensor up = up_.slice_rows(0, n);
    tensor down_out = down_out_.slice_rows(0, n);

    kernel::embedding(tok, m.weights_.token_embd, x);

    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& w = m.weights_.layers[l];

        // Attention：k / v 直接写入 KV Cache 对应切片
        tensor k = state.k_cache_[l].slice_rows(start_pos, n);
        tensor v = state.v_cache_[l].slice_rows(start_pos, n);

        kernel::rmsnorm(x, w.attn_norm, norm, cfg.rms_norm_eps);
        kernel::matmul(norm, w.q_proj, q);
        kernel::matmul(norm, w.k_proj, k);
        kernel::matmul(norm, w.v_proj, v);

        tensor q_h = q.reshape(n * cfg.num_heads, cfg.head_dim);
        tensor k_h = k.reshape(n * cfg.num_kv_heads, cfg.head_dim);
        kernel::rmsnorm(q_h, w.q_norm, q_h, cfg.rms_norm_eps);
        kernel::rmsnorm(k_h, w.k_norm, k_h, cfg.rms_norm_eps);

        kernel::rope(q, k, start_pos, cfg.head_dim, cfg.rope_theta);

        tensor k_full = state.k_cache_[l].slice_rows(0, total);
        tensor v_full = state.v_cache_[l].slice_rows(0, total);
        kernel::gqa(q, k_full, v_full, attn_out, start_pos, cfg.head_dim);

        kernel::matmul(attn_out, w.o_proj, o_out);
        kernel::add(x, o_out, x);

        // FFN (SwiGLU)
        kernel::rmsnorm(x, w.ffn_norm, norm, cfg.rms_norm_eps);
        kernel::matmul(norm, w.gate_proj, gate);
        kernel::matmul(norm, w.up_proj, up);
        kernel::swiglu(gate, up, gate);
        kernel::matmul(gate, w.down_proj, down_out);
        kernel::add(x, down_out, x);
    }

    // Final Norm & LM Head
    tensor last_x = x.slice_rows(n - 1, 1);
    tensor last_norm = norm_.slice_rows(0, 1);
    kernel::rmsnorm(last_x, m.weights_.output_norm, last_norm,
                    cfg.rms_norm_eps);
    kernel::matmul(last_norm, m.weights_.lm_head, logits_);

    return logits_;
}

}  // namespace nanollm