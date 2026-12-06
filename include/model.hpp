#pragma once

#include <cstdint>
#include <string_view>

#include "allocator.hpp"

namespace nanollm {

struct chat_template_spec {
    std::string_view system_prefix;
    std::string_view system_suffix;
    std::string_view user_prefix;
    std::string_view user_suffix;
    std::string_view assistant_turn_end;
};

struct model {
public:
    [[nodiscard]] std::uint32_t vocab_size() const noexcept {
        return vocab_size_;
    }

    [[nodiscard]] std::uint32_t max_position_embeddings() const noexcept {
        return max_position_embeddings_;
    }

    [[nodiscard]] const chat_template_spec& chat_template() const noexcept {
        return chat_template_;
    }

protected:
    explicit model(chat_template_spec chat_template) noexcept
        : chat_template_(chat_template) {}

    model(const model&) = delete;
    model& operator=(const model&) = delete;
    model(model&&) noexcept = default;
    model& operator=(model&&) noexcept = default;
    ~model() = default;

    // 声明在基类中，确保析构顺序晚于派生类的 tensor 视图成员
    allocator weight_alloc_;
    std::uint32_t vocab_size_ = 0;
    std::uint32_t max_position_embeddings_ = 0;
    chat_template_spec chat_template_{};
};

// 前向声明计算图模板，供各具体模型做友元授权
template <typename model_t>
class compute_graph;

}  // namespace nanollm