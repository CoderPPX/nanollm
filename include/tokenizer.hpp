#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gguf_loader.hpp"

namespace nanollm {

class tokenizer {
public:
    explicit tokenizer(const gguf_loader& loader);

    tokenizer(const tokenizer&) = delete;
    tokenizer& operator=(const tokenizer&) = delete;
    tokenizer(tokenizer&&) noexcept = default;
    tokenizer& operator=(tokenizer&&) noexcept = default;
    ~tokenizer() = default;

    [[nodiscard]] std::vector<std::int32_t> encode(
        std::string_view text, bool parse_special = true) const;

    [[nodiscard]] std::string decode(std::span<const std::int32_t> token_ids,
                                     bool skip_special = true) const;

    // 返回单个 token 对应的原始 UTF-8 字节片段（供上层 chat
    // 流式拼接多字节字符）
    [[nodiscard]] std::string_view decode_token_bytes(
        std::int32_t token_id, bool skip_special = true) const;

    [[nodiscard]] bool is_eog(std::int32_t token_id) const noexcept {
        return eog_ids_.contains(token_id);
    }

    [[nodiscard]] std::int32_t bos_id() const noexcept { return bos_id_; }
    [[nodiscard]] std::int32_t eos_id() const noexcept { return eos_id_; }
    [[nodiscard]] std::uint32_t vocab_size() const noexcept {
        return static_cast<std::uint32_t>(id_to_bytes_.size());
    }

private:
    struct string_hash {
        using is_transparent = void;
        [[nodiscard]] std::size_t operator()(
            std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
    };

    struct merge_entry {
        std::uint32_t rank;
        std::int32_t merged_id;
    };

    void encode_segment(std::string_view segment,
                        std::vector<std::int32_t>& out) const;
    void bpe_merge(std::vector<std::int32_t>& ids) const;

    std::vector<std::string> id_to_bytes_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, std::int32_t, string_hash, std::equal_to<>>
        token_to_id_;
    std::unordered_map<std::uint64_t, merge_entry> merge_rules_;

    // 按长度降序排列，保证最长优先匹配
    std::vector<std::pair<std::string, std::int32_t>> special_tokens_;
    std::array<std::int32_t, 256> byte_to_token_id_{};

    std::int32_t bos_id_ = -1;
    std::int32_t eos_id_ = -1;
    std::unordered_set<std::int32_t> eog_ids_;
};

}  // namespace nanollm