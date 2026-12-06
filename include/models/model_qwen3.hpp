#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "../allocator.hpp"
#include "../compute_graph.hpp"
#include "../gguf_loader.hpp"
#include "../model.hpp"
#include "../tensor.hpp"

namespace nanollm {

class model_qwen3 : public model {
public:
    struct config_t {
        std::uint32_t num_layers = 0;
        std::uint32_t hidden_size = 0;
        std::uint32_t intermediate_size = 0;
        std::uint32_t num_heads = 0;
        std::uint32_t num_kv_heads = 0;
        std::uint32_t head_dim = 0;
        float rms_norm_eps = 1e-6f;
        float rope_theta = 1000000.0f;
        bool tie_word_embeddings = false;
    };

    class state_t {
    public:
        state_t(const model_qwen3& m, std::uint32_t context_size);

        state_t(const state_t&) = delete;
        state_t& operator=(const state_t&) = delete;
        state_t(state_t&&) noexcept = default;
        state_t& operator=(state_t&&) noexcept = default;
        ~state_t() = default;

        void reset();

    private:
        friend class compute_graph<model_qwen3>;

        allocator alloc_;
        std::vector<tensor> k_cache_;
        std::vector<tensor> v_cache_;
    };

    explicit model_qwen3(const gguf_loader& loader);

    model_qwen3(const model_qwen3&) = delete;
    model_qwen3& operator=(const model_qwen3&) = delete;
    model_qwen3(model_qwen3&&) noexcept = default;
    model_qwen3& operator=(model_qwen3&&) noexcept = default;
    ~model_qwen3() = default;

    [[nodiscard]] const config_t& config() const noexcept { return config_; }

private:
    friend class compute_graph<model_qwen3>;

    struct layer_weights {
        tensor attn_norm{};
        tensor q_proj{};
        tensor k_proj{};
        tensor v_proj{};
        tensor q_norm{};
        tensor k_norm{};
        tensor o_proj{};

        tensor ffn_norm{};
        tensor gate_proj{};
        tensor up_proj{};
        tensor down_proj{};
    };

    struct weights_t {
        tensor token_embd{};
        std::vector<layer_weights> layers;
        tensor output_norm{};
        tensor lm_head{};
    };

    static constexpr chat_template_spec k_chat_template{
        .system_prefix = "<|im_start|>system\n",
        .system_suffix = "<|im_end|>\n",
        .user_prefix = "<|im_start|>user\n",
        .user_suffix = "<|im_end|>\n<|im_start|>assistant\n",
        .assistant_turn_end = "<|im_end|>",
    };

    config_t config_{};
    weights_t weights_{};
};

template <>
class compute_graph<model_qwen3> {
public:
    compute_graph(const model_qwen3& m, std::uint32_t context_size);

    compute_graph(const compute_graph&) = delete;
    compute_graph& operator=(const compute_graph&) = delete;
    compute_graph(compute_graph&&) noexcept = default;
    compute_graph& operator=(compute_graph&&) noexcept = default;
    ~compute_graph() = default;

    [[nodiscard]] tensor forward(const model_qwen3& m,
                                 model_qwen3::state_t& state,
                                 std::span<const std::int32_t> tokens,
                                 std::uint32_t start_pos);

private:
    allocator act_alloc_;
    std::uint32_t max_context_size_ = 0;

    // 独立物理显存槽
    tensor token_ids_{};  // [1, S], int32
    tensor x_{};          // [S, hidden_size]
    tensor norm_{};       // [S, hidden_size]
    tensor buf_a_{};      // [S, max(q_dim, intermediate_size)]
    tensor buf_b_{};      // [S, max(q_dim, intermediate_size)]
    tensor logits_{};     // [1, vocab_size]

    // 逻辑激活视图
    tensor q_{};         // -> buf_a_ @ 0, [S, q_dim]
    tensor attn_out_{};  // -> buf_b_ @ 0, [S, q_dim]
    tensor o_out_{};     // -> norm_  @ 0, [S, hidden_size]
    tensor gate_{};      // -> buf_a_ @ 0, [S, intermediate_size]
    tensor up_{};        // -> buf_b_ @ 0, [S, intermediate_size]
    tensor down_out_{};  // -> norm_  @ 0, [S, hidden_size]
};

static_assert(has_compute_graph<model_qwen3>);

}  // namespace nanollm