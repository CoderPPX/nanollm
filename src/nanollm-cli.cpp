#include <fmt/format.h>

#include <charconv>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>

#include "chat.hpp"
#include "context.hpp"
#include "gguf_loader.hpp"
#include "models/model_qwen3.hpp"
#include "tokenizer.hpp"

namespace {

struct options {
    std::string model_path;
    std::uint32_t ctx_size = 0;  // 0 = 取默认上限
    std::uint32_t max_new = 0;   // 0 = 用满剩余窗口
    std::string system_prompt;
    std::string one_shot;
    bool stream = true;
};

void usage() {
    fmt::print(stderr,
               R"(usage: nanollm-cli <model.gguf> [options]

  --ctx N          上下文窗口长度（默认 4096）
  --system TEXT    system prompt
  --max-new N      单轮最多生成 token 数
  --prompt TEXT    单轮模式：处理完直接退出
  --no-stream      关闭逐 token 输出
)");
}

std::uint32_t parse_u32(std::string_view arg, std::string_view val) {
    std::uint32_t out = 0;
    const auto [ptr, ec] =
        std::from_chars(val.data(), val.data() + val.size(), out);
    if (ec != std::errc{} || ptr != val.data() + val.size() || out == 0 ||
        out > 0xFFFFF) {
        throw std::invalid_argument(fmt::format(
            "{} expects a positive token count, got '{}'", arg, val));
    }
    return out;
}

options parse_args(int argc, char** argv) {
    options opt;
    auto need_value = [&](int& i, std::string_view flag) -> std::string_view {
        if (++i >= argc) {
            throw std::invalid_argument(
                fmt::format("missing value for {}", flag));
        }
        return argv[i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            usage();
            std::exit(0);
        } else if (arg == "--ctx") {
            opt.ctx_size = parse_u32(arg, need_value(i, arg));
        } else if (arg == "--max-new") {
            opt.max_new = parse_u32(arg, need_value(i, arg));
        } else if (arg == "--system") {
            opt.system_prompt = need_value(i, arg);
        } else if (arg == "--prompt") {
            opt.one_shot = need_value(i, arg);
        } else if (arg == "--no-stream") {
            opt.stream = false;
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::invalid_argument(fmt::format("unknown flag {}", arg));
        } else if (opt.model_path.empty()) {
            opt.model_path = std::string(arg);
        } else {
            throw std::invalid_argument(
                fmt::format("unexpected argument {}", arg));
        }
    }

    if (opt.model_path.empty()) {
        usage();
        throw std::invalid_argument("missing GGUF path");
    }
    return opt;
}

constexpr std::uint32_t k_default_ctx = 4096;

void run_turn(nanollm::chat<nanollm::model_qwen3>& session, const options& opt,
              std::string_view text) {
    auto sink = [](std::string_view chunk) {
        fmt::print("{}", chunk);
        std::fflush(stdout);
    };

    const auto t0 = std::chrono::steady_clock::now();
    const std::string reply =
        opt.stream ? session.send(text, sink, opt.max_new)
                   : session.send(text, [](std::string_view) {}, opt.max_new);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();

    if (!opt.stream) {
        fmt::print("{}\n", reply);
    }
    fmt::print(stderr, "\n[{} ms · ctx {}/{}]\n", ms,
               session.ctx().used_tokens(), session.ctx().context_window());
}

}  // namespace

int main(int argc, char** argv) {
    // try {
    const options opt = parse_args(argc, argv);

    nanollm::gguf_loader loader(opt.model_path);
    nanollm::model_qwen3 model(loader);
    nanollm::tokenizer tokenizer(loader);

    const auto& cfg = model.config();
    std::uint32_t ctx_size = opt.ctx_size ? opt.ctx_size : k_default_ctx;
    ctx_size = std::min(ctx_size, model.max_position_embeddings());

    const std::uint32_t elem =
        loader.get_tensor_info("token_embd.weight").type ==
                nanollm::ggml_type::f32
            ? 4u
            : 2u;
    const double kv_mib = 2.0 * cfg.num_layers * ctx_size * cfg.num_kv_heads *
                          cfg.head_dim * elem / 1048576.0;

    fmt::print(stderr,
               "gguf v{} · {} tensors · {} meta\n"
               "qwen3 layers={} hidden={} heads={}/{} ffn={} vocab={}\n"
               "ctx={} (max {}) · kv cache {:.1f} MiB\n",
               loader.version(), loader.tensor_count(), loader.meta_count(),
               cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads,
               cfg.intermediate_size, model.vocab_size(), ctx_size,
               model.max_position_embeddings(), kv_mib);

    nanollm::context<nanollm::model_qwen3> ctx(std::move(model), ctx_size);
    nanollm::chat<nanollm::model_qwen3> session(
        std::move(ctx), std::move(tokenizer), opt.system_prompt);

    if (!opt.one_shot.empty()) {
        run_turn(session, opt, opt.one_shot);
        return 0;
    }

    fmt::print(stderr, "输入内容回车发送 · /clear 清空 · Ctrl-D 退出\n");
    std::string line;
    for (;;) {
        fmt::print(stderr, "\n> ");
        std::fflush(stderr);
        if (!std::getline(std::cin, line)) {
            fmt::print(stderr, "\n");
            break;
        }
        if (line.empty() || line[0] != '/') {
            if (!line.empty()) run_turn(session, opt, line);
            continue;
        }
        if (line == "/clear") {
            session.clear();
            fmt::print(stderr, "[cleared]\n");
        } else if (line == "/quit" || line == "/exit") {
            break;
        } else {
            fmt::print(stderr, "unknown command {}\n", line);
        }
    }
    return 0;
    // } catch (const std::exception& e) {
    //     fmt::print(stderr, "nanollm: {}\n", e.what());
    //     return 1;
    // }
}