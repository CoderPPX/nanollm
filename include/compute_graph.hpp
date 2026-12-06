#pragma once

#include <concepts>
#include <cstdint>
#include <span>

#include "model.hpp"
#include "tensor.hpp"

namespace nanollm {

template <typename model_t>
class compute_graph;

template <typename model_t>
concept has_compute_graph =
    std::derived_from<model_t, model> && (!std::same_as<model_t, model>) &&
    requires { typename model_t::state_t; } &&
    std::movable<typename model_t::state_t> &&
    std::constructible_from<typename model_t::state_t, const model_t&,
                            std::uint32_t> &&
    std::movable<compute_graph<model_t>> &&
    std::constructible_from<compute_graph<model_t>, const model_t&,
                            std::uint32_t> &&
    requires(compute_graph<model_t>& graph, const model_t& m,
             typename model_t::state_t& state,
             std::span<const std::int32_t> tokens, std::uint32_t start_pos) {
        { state.reset() } -> std::same_as<void>;
        { graph.forward(m, state, tokens, start_pos) } -> std::same_as<tensor>;
    };

}  // namespace nanollm