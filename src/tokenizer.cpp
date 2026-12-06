#include "../include/tokenizer.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <ranges>
#include <stdexcept>

namespace nanollm {

static constexpr std::uint64_t pack_pair(std::int32_t left,
                                         std::int32_t right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left))
            << 32) |
           static_cast<std::uint32_t>(right);
}

static std::string encode_utf8(char32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

static char32_t next_utf8(std::string_view text, std::size_t& pos) noexcept {
    const auto b0 = static_cast<std::uint8_t>(text[pos]);
    if (b0 < 0x80) {
        pos += 1;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < text.size()) {
        const auto b1 = static_cast<std::uint8_t>(text[pos + 1]);
        if ((b1 & 0xC0) == 0x80) {
            pos += 2;
            return ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        }
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < text.size()) {
        const auto b1 = static_cast<std::uint8_t>(text[pos + 1]);
        const auto b2 = static_cast<std::uint8_t>(text[pos + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            pos += 3;
            return ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        }
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < text.size()) {
        const auto b1 = static_cast<std::uint8_t>(text[pos + 1]);
        const auto b2 = static_cast<std::uint8_t>(text[pos + 2]);
        const auto b3 = static_cast<std::uint8_t>(text[pos + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            pos += 4;
            return ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) |
                   ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        }
    }
    pos += 1;
    return 0xFFFD;
}

// 轻量 UTF-8 预分词（对齐 Qwen3 / GPT-4 正则顺序：
// 英文缩写 -> 字母/中文词 -> 单数字 -> 标点 -> 空白与换行）
static bool is_ascii_space(char32_t cp) noexcept {
    return cp == U' ' || cp == U'\t' || cp == U'\n' || cp == U'\r' ||
           cp == U'\f' || cp == U'\v';
}

static bool is_digit(char32_t cp) noexcept { return cp >= U'0' && cp <= U'9'; }

static bool is_letter(char32_t cp) noexcept {
    if (cp < 0x80) {
        return (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z');
    }
    // 非 ASCII 中排除常见标点、数学/箭头符号、全角标点与 Emoji
    // 区，其余按文字处理
    return !((cp >= 0x0080 && cp <= 0x00BF) || cp == 0x00D7 || cp == 0x00F7 ||
             (cp >= 0x2000 && cp <= 0x2BFF) || (cp >= 0x3000 && cp <= 0x303F) ||
             (cp >= 0xFE30 && cp <= 0xFE6F) || (cp >= 0xFF00 && cp <= 0xFF0F) ||
             (cp >= 0xFF1A && cp <= 0xFF20) || (cp >= 0xFF3B && cp <= 0xFF40) ||
             (cp >= 0xFF5B && cp <= 0xFF65) ||
             (cp >= 0x1F000 && cp <= 0x1FAFF));
}

static bool is_punct(char32_t cp) noexcept {
    return !is_ascii_space(cp) && !is_letter(cp) && !is_digit(cp);
}

static std::size_t match_contraction(std::string_view s) noexcept {
    if (s.size() < 2 || s[0] != '\'') return 0;
    auto lower = [](char ch) -> char {
        return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a')
                                        : ch;
    };
    const char c1 = lower(s[1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (s.size() >= 3) {
        const char c2 = lower(s[2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

static std::vector<std::string_view> pretokenize(std::string_view text) {
    std::vector<std::string_view> pieces;
    std::size_t pos = 0;

    auto peek_letter = [&](std::size_t idx) {
        return idx < text.size() && is_letter(next_utf8(text, idx));
    };
    auto peek_punct = [&](std::size_t idx) {
        return idx < text.size() && is_punct(next_utf8(text, idx));
    };

    while (pos < text.size()) {
        // 1. 英文缩写：'s, 't, 're, 've, 'm, 'll, 'd
        if (const std::size_t len = match_contraction(text.substr(pos));
            len > 0) {
            pieces.push_back(text.substr(pos, len));
            pos += len;
            continue;
        }

        const std::size_t start = pos;
        std::size_t probe = pos;
        const char32_t first = next_utf8(text, probe);

        // 2.
        // 字母/文字序列（允许带一个非换行、非数字的前导字符，如前导空格或标点）
        if (is_letter(first) || (first != U'\r' && first != U'\n' &&
                                 !is_digit(first) && peek_letter(probe))) {
            pos = probe;
            while (pos < text.size()) {
                std::size_t next = pos;
                if (!is_letter(next_utf8(text, next))) break;
                pos = next;
            }
            pieces.push_back(text.substr(start, pos - start));
            continue;
        }

        // 3. 单个数字（Qwen3 按单数字切分）
        if (is_digit(first)) {
            pieces.push_back(text.substr(start, probe - start));
            pos = probe;
            continue;
        }

        // 4. 标点/符号序列（允许带单个前导空格与尾随换行）
        if (is_punct(first) || (first == U' ' && peek_punct(probe))) {
            pos = probe;
            while (pos < text.size()) {
                std::size_t next = pos;
                if (!is_punct(next_utf8(text, next))) break;
                pos = next;
            }
            while (pos < text.size() &&
                   (text[pos] == '\r' || text[pos] == '\n')) {
                ++pos;
            }
            pieces.push_back(text.substr(start, pos - start));
            continue;
        }

        // 5. 空白与换行
        if (first == U'\r' || first == U'\n') {
            pos = probe;
            while (pos < text.size() &&
                   (text[pos] == '\r' || text[pos] == '\n')) {
                ++pos;
            }
            pieces.push_back(text.substr(start, pos - start));
            continue;
        }

        // 连续非换行空白：若紧跟换行则一并吞入，否则留出最后一个空白给后续词/标点
        pos = probe;
        while (pos < text.size()) {
            const char ch = text[pos];
            if (ch != ' ' && ch != '\t' && ch != '\f' && ch != '\v') break;
            ++pos;
        }
        if (pos < text.size() && (text[pos] == '\r' || text[pos] == '\n')) {
            while (pos < text.size() &&
                   (text[pos] == '\r' || text[pos] == '\n')) {
                ++pos;
            }
        } else if (pos - start > 1 && pos < text.size()) {
            --pos;
        }
        pieces.push_back(text.substr(start, pos - start));
    }
    return pieces;
}

tokenizer::tokenizer(const gguf_loader& loader) {
    // GPT-2 Byte-level BPE 256 字节 <-> Unicode 码点映射表
    struct gpt2_byte_tables {
        std::array<std::string, 256> byte_to_utf8;
        std::unordered_map<char32_t, std::uint8_t> cp_to_byte;

        gpt2_byte_tables() {
            auto is_direct = [](std::uint32_t b) {
                return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                       (b >= 174 && b <= 255);
            };
            char32_t extra = 256;
            for (std::uint32_t b = 0; b < 256; ++b) {
                const char32_t cp =
                    is_direct(b) ? static_cast<char32_t>(b) : extra++;
                byte_to_utf8[b] = encode_utf8(cp);
                cp_to_byte.emplace(cp, static_cast<std::uint8_t>(b));
            }
        }
    };

    const auto tokens = loader.get_meta_string_array("tokenizer.ggml.tokens");
    const auto merges = loader.get_meta_string_array("tokenizer.ggml.merges");
    const auto vocab_n = tokens.size();

    std::span<const std::int32_t> types;
    if (loader.has_meta("tokenizer.ggml.token_type")) {
        types =
            loader.get_meta_array<std::int32_t>("tokenizer.ggml.token_type");
    }
    const auto type_bytes = std::as_bytes(types);

    is_special_.assign(vocab_n, false);

    const gpt2_byte_tables tables;
    id_to_bytes_.reserve(vocab_n);
    token_to_id_.reserve(vocab_n);

    for (std::size_t i = 0; i < vocab_n; ++i) {
        const auto id = static_cast<std::int32_t>(i);
        const std::string_view raw = tokens[i];
        token_to_id_.emplace(std::string(raw), id);

        // 按字节读取以兼容未对齐的 GGUF mmap 元数据区：
        // 3 = CONTROL（decode 默认跳过），4 = USER_DEFINED（如 <think>，decode
        // 保留）
        std::int32_t tok_type = 1;
        if (i < types.size()) {
            const auto slice =
                type_bytes.subspan(i * sizeof(tok_type), sizeof(tok_type));
            std::memcpy(&tok_type, slice.data(), sizeof(tok_type));
        }
        const bool is_control = (tok_type == 3);
        const bool is_literal_special = is_control || (tok_type == 4);
        is_special_[i] = is_control;

        if (is_literal_special) {
            id_to_bytes_.emplace_back(raw);
            if (!raw.empty()) {
                special_tokens_.emplace_back(std::string(raw), id);
            }
        } else {
            // 预解码 GPT-2 Unicode 符号为真实 UTF-8 字节
            std::string decoded;
            decoded.reserve(raw.size());
            std::size_t pos = 0;
            while (pos < raw.size()) {
                const char32_t cp = next_utf8(raw, pos);
                if (const auto it = tables.cp_to_byte.find(cp);
                    it != tables.cp_to_byte.end()) {
                    decoded.push_back(static_cast<char>(it->second));
                }
            }
            id_to_bytes_.push_back(std::move(decoded));
        }
    }

    std::ranges::sort(special_tokens_, [](const auto& a, const auto& b) {
        return a.first.size() > b.first.size();
    });

    for (std::uint32_t b = 0; b < 256; ++b) {
        const auto it = token_to_id_.find(tables.byte_to_utf8[b]);
        if (it == token_to_id_.end()) {
            throw std::runtime_error(
                fmt::format("missing byte token for 0x{:02x}", b));
        }
        byte_to_token_id_[b] = it->second;
    }

    merge_rules_.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string_view rule = merges[rank];
        const std::size_t sp = rule.find(' ');
        if (sp == std::string_view::npos) continue;

        const std::string_view left = rule.substr(0, sp);
        const std::string_view right = rule.substr(sp + 1);
        const auto it_l = token_to_id_.find(left);
        const auto it_r = token_to_id_.find(right);
        const auto it_m = token_to_id_.find(fmt::format("{}{}", left, right));
        if (it_l != token_to_id_.end() && it_r != token_to_id_.end() &&
            it_m != token_to_id_.end()) {
            merge_rules_.emplace(
                pack_pair(it_l->second, it_r->second),
                merge_entry{static_cast<std::uint32_t>(rank), it_m->second});
        }
    }

    if (loader.has_meta("tokenizer.ggml.bos_token_id")) {
        bos_id_ = static_cast<std::int32_t>(
            loader.get_meta<std::uint32_t>("tokenizer.ggml.bos_token_id"));
    }
    if (loader.has_meta("tokenizer.ggml.eos_token_id")) {
        eos_id_ = static_cast<std::int32_t>(
            loader.get_meta<std::uint32_t>("tokenizer.ggml.eos_token_id"));
        eog_ids_.insert(eos_id_);
    }

    for (std::string_view name :
         {"<|endoftext|>", "<|im_end|>", "<|eot_id|>"}) {
        if (const auto it = token_to_id_.find(name); it != token_to_id_.end()) {
            eog_ids_.insert(it->second);
        }
    }
}

std::vector<std::int32_t> tokenizer::encode(std::string_view text,
                                            bool parse_special) const {
    std::vector<std::int32_t> result;
    if (!parse_special || special_tokens_.empty()) {
        encode_segment(text, result);
        return result;
    }

    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t best_pos = std::string_view::npos;
        std::size_t best_len = 0;
        std::int32_t best_id = -1;

        for (const auto& [tok, id] : special_tokens_) {
            const std::size_t found = text.find(tok, pos);
            if (found != std::string_view::npos &&
                (found < best_pos ||
                 (found == best_pos && tok.size() > best_len))) {
                best_pos = found;
                best_len = tok.size();
                best_id = id;
            }
        }

        if (best_pos == std::string_view::npos) {
            encode_segment(text.substr(pos), result);
            break;
        }
        if (best_pos > pos) {
            encode_segment(text.substr(pos, best_pos - pos), result);
        }
        result.push_back(best_id);
        pos = best_pos + best_len;
    }
    return result;
}

void tokenizer::encode_segment(std::string_view segment,
                               std::vector<std::int32_t>& out) const {
    std::vector<std::int32_t> piece_ids;
    for (const std::string_view piece : pretokenize(segment)) {
        piece_ids.clear();
        piece_ids.reserve(piece.size());
        for (const char ch : piece) {
            piece_ids.push_back(
                byte_to_token_id_[static_cast<std::uint8_t>(ch)]);
        }
        bpe_merge(piece_ids);
        out.insert(out.end(), piece_ids.begin(), piece_ids.end());
    }
}

void tokenizer::bpe_merge(std::vector<std::int32_t>& ids) const {
    while (ids.size() >= 2) {
        std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
        std::uint64_t best_pair = 0;
        std::int32_t best_merged = -1;

        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            const std::uint64_t key = pack_pair(ids[i], ids[i + 1]);
            if (const auto it = merge_rules_.find(key);
                it != merge_rules_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_pair = key;
                best_merged = it->second.merged_id;
            }
        }

        if (best_merged < 0) break;

        std::size_t write = 0;
        for (std::size_t read = 0; read < ids.size();) {
            if (read + 1 < ids.size() &&
                pack_pair(ids[read], ids[read + 1]) == best_pair) {
                ids[write++] = best_merged;
                read += 2;
            } else {
                ids[write++] = ids[read++];
            }
        }
        ids.resize(write);
    }
}

std::string tokenizer::decode(std::span<const std::int32_t> token_ids,
                              bool skip_special) const {
    std::string out;
    for (const std::int32_t id : token_ids) {
        out.append(decode_token_bytes(id, skip_special));
    }
    return out;
}

std::string_view tokenizer::decode_token_bytes(std::int32_t token_id,
                                               bool skip_special) const {
    if (token_id < 0 ||
        static_cast<std::size_t>(token_id) >= id_to_bytes_.size()) {
        throw std::out_of_range(
            fmt::format("token_id {} out of range", token_id));
    }
    if (skip_special && is_special_[static_cast<std::size_t>(token_id)]) {
        return {};
    }
    return id_to_bytes_[static_cast<std::size_t>(token_id)];
}

}  // namespace nanollm