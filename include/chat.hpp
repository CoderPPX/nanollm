#pragma once

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "context.hpp"
#include "tokenizer.hpp"

namespace nanollm {

template <has_compute_graph model_t>
struct chat {
public:
    enum class role_t {
        user,
        assistant,
    };

    struct message {
        role_t role;
        std::string content;
    };

    chat(context<model_t> ctx, tokenizer tok, std::string system_prompt = {})
        : ctx_(std::move(ctx)),
          tok_(std::move(tok)),
          system_prompt_(std::move(system_prompt)) {}

    chat(const chat&) = delete;
    chat& operator=(const chat&) = delete;
    chat(chat&&) noexcept = default;
    chat& operator=(chat&&) noexcept = default;
    ~chat() = default;

    struct default_callback {
        constexpr void operator()(std::string_view s) const noexcept {
            fmt::print("{}", s);
        }
    };

    template <typename Callback = default_callback>
        requires std::invocable<Callback&, std::string_view>
    [[nodiscard]] std::string send(std::string_view user_message,
                                   Callback&& on_chunk = {},
                                   std::uint32_t max_new_tokens = 0) {
        const auto& tpl = ctx_.model().chat_template();
        std::vector<std::int32_t> prompt_ids;

        auto append_encoded = [&](std::string_view text, bool parse_special) {
            if (text.empty()) return;
            auto encoded = tok_.encode(text, parse_special);
            prompt_ids.insert(prompt_ids.end(), encoded.begin(), encoded.end());
        };

        if (ctx_.used_tokens() == 0) {
            if (!system_prompt_.empty()) {
                append_encoded(tpl.system_prefix, true);
                append_encoded(system_prompt_, false);
                append_encoded(tpl.system_suffix, true);
            }
        } else {
            constexpr std::string_view k_end_think = "</think>";
            const std::string& prev_reply = history_.back().content;
            if (const std::size_t pos = prev_reply.find(k_end_think);
                pos != std::string::npos) {
                std::string_view clean = std::string_view(prev_reply)
                                             .substr(pos + k_end_think.size());
                while (!clean.empty() && clean.front() == '\n') {
                    clean.remove_prefix(1);
                }
                ctx_.rewind(last_assistant_pos_);
                pending_id_.reset();
                append_encoded(clean, false);
            } else if (pending_id_) {
                prompt_ids.push_back(*pending_id_);
                pending_id_.reset();
            }
            append_encoded(tpl.assistant_turn_end, true);
            if (!tpl.assistant_turn_end.ends_with('\n')) {
                append_encoded("\n", true);
            }
        }

        append_encoded(tpl.user_prefix, true);
        append_encoded(user_message, false);
        append_encoded(tpl.user_suffix, true);

        std::int32_t next_id = ctx_.prefill(prompt_ids);
        last_assistant_pos_ = ctx_.used_tokens();
        const std::uint32_t limit =
            max_new_tokens == 0 ? ctx_.free_tokens()
                                : std::min(max_new_tokens, ctx_.free_tokens());

        std::string reply;
        std::string pending;

        for (std::uint32_t generated = 0;; ++generated) {
            if (tok_.is_eog(next_id)) {
                break;
            }

            pending.append(tok_.decode_token_bytes(next_id));
            if (const std::size_t ready = utf8_complete_prefix(pending);
                ready > 0) {
                const std::string_view chunk(pending.data(), ready);
                reply.append(chunk);
                on_chunk(chunk);
                pending.erase(0, ready);
            }

            if (generated + 1 >= limit || ctx_.free_tokens() == 0) {
                break;
            }
            next_id = ctx_.decode(next_id);
        }

        if (!pending.empty()) {
            reply.append(pending);
            on_chunk(pending);
        }

        history_.push_back({role_t::user, std::string(user_message)});
        history_.push_back({role_t::assistant, reply});
        return reply;
    }

    void clear() {
        history_.clear();
        ctx_.clear();
        last_assistant_pos_ = 0;
        pending_id_.reset();
    }

    [[nodiscard]] const std::vector<message>& history() const noexcept {
        return history_;
    }

    [[nodiscard]] const context<model_t>& ctx() const noexcept { return ctx_; }

private:
    [[nodiscard]] static std::size_t utf8_complete_prefix(
        std::string_view bytes) noexcept {
        std::size_t pos = 0;
        while (pos < bytes.size()) {
            const auto lead = static_cast<std::uint8_t>(bytes[pos]);
            std::size_t len = 1;
            if (lead < 0x80) {
                len = 1;
            } else if ((lead & 0xE0) == 0xC0) {
                len = 2;
            } else if ((lead & 0xF0) == 0xE0) {
                len = 3;
            } else if ((lead & 0xF8) == 0xF0) {
                len = 4;
            }
            if (pos + len > bytes.size()) {
                break;
            }
            pos += len;
        }
        return pos;
    }

    context<model_t> ctx_;
    tokenizer tok_;
    std::string system_prompt_;
    std::vector<message> history_;
    std::uint32_t last_assistant_pos_ = 0;
    std::optional<std::int32_t> pending_id_;
};

}  // namespace nanollm