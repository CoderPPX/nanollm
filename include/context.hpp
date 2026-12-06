#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

#include "compute_graph.hpp"
#include "kernel.hpp"

namespace nanollm {

template <has_compute_graph model_t>
class context {
public:
    context(model_t m, std::uint32_t context_window)
        : model_(std::move(m)),
          state_(model_, context_window),
          graph_(model_, context_window),
          context_window_(context_window) {}

    context(const context&) = delete;
    context& operator=(const context&) = delete;
    context(context&&) noexcept = default;
    context& operator=(context&&) noexcept = default;
    ~context() = default;

    [[nodiscard]] std::int32_t prefill(
        std::span<const std::int32_t> token_ids) {
        const auto count = static_cast<std::uint32_t>(token_ids.size());
        if (count == 0 || count > free_tokens()) {
            throw std::out_of_range("context::prefill invalid token count");
        }

        tensor logits = graph_.forward(model_, state_, token_ids, used_tokens_);
        used_tokens_ += count;

        std::int32_t next_id = 0;
        kernel::sampling(logits, next_id, 0.6, 0.9, 20);
        return next_id;
    }

    [[nodiscard]] std::int32_t decode(std::int32_t token_id) {
        return prefill(std::span<const std::int32_t>{&token_id, 1});
    }

    void clear() {
        state_.reset();
        used_tokens_ = 0;
    }

    void rewind(std::uint32_t pos) {
        if (pos > used_tokens_) {
            throw std::out_of_range("context::rewind out of range");
        }
        used_tokens_ = pos;
    }

    [[nodiscard]] const model_t& model() const noexcept { return model_; }

    [[nodiscard]] std::uint32_t context_window() const noexcept {
        return context_window_;
    }

    [[nodiscard]] std::uint32_t used_tokens() const noexcept {
        return used_tokens_;
    }

    [[nodiscard]] std::uint32_t free_tokens() const noexcept {
        return context_window_ - used_tokens_;
    }

private:
    model_t model_;
    typename model_t::state_t state_;
    compute_graph<model_t> graph_;

    std::uint32_t context_window_ = 0;
    std::uint32_t used_tokens_ = 0;
};

}  // namespace nanollm