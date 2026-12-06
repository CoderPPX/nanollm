#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace nanollm {

using std::size_t;
using std::uint32_t;

enum dtype : uint32_t {
    fp32 = 0,
    fp16 = 1,
    bf16 = 2,
    int32 = 3,
};

constexpr uint32_t dtype_size(uint32_t type) noexcept {
    switch (type) {
        case dtype::fp32:
            return 4;
        case dtype::fp16:
            return 2;
        case dtype::bf16:
            return 2;
        case dtype::int32:
            return 4;
        default:
            return 0;
    }
}

struct tensor {
    uint32_t type;  // fp32, fp16, bf16 ...
    uint32_t size;  // bytes
    uint32_t shape[2];
    uint32_t stride[2];  // unused
    void* memory;

    template <typename T>
    [[nodiscard]] constexpr T* data() const noexcept {
        return static_cast<T*>(memory);
    }

    [[nodiscard]] constexpr uint32_t num_elements() const noexcept {
        return shape[0] * shape[1];
    }

    [[nodiscard]] constexpr uint32_t row_bytes() const noexcept {
        return shape[1] * dtype_size(type);
    }

    [[nodiscard]] tensor slice_rows(uint32_t start_row,
                                    uint32_t num_rows) const {
        if (start_row > shape[0] || num_rows > shape[0] - start_row) {
            throw std::out_of_range("tensor::slice_rows out of range");
        }
        const size_t offset = static_cast<size_t>(start_row) * row_bytes();
        return tensor{
            .type = type,
            .size = num_rows * row_bytes(),
            .shape = {num_rows, shape[1]},
            .stride = {shape[1], 1},
            .memory = static_cast<std::uint8_t*>(memory) + offset,
        };
    }

    [[nodiscard]] tensor slice_cols(uint32_t start_col,
                                    uint32_t num_cols) const {
        if (shape[0] != 1) {
            throw std::logic_error(
                "tensor::slice_cols requires single-row tensor");
        }
        if (start_col > shape[1] || num_cols > shape[1] - start_col) {
            throw std::out_of_range("tensor::slice_cols out of range");
        }
        const size_t offset = static_cast<size_t>(start_col) * dtype_size(type);
        return tensor{
            .type = type,
            .size = num_cols * dtype_size(type),
            .shape = {1, num_cols},
            .stride = {num_cols, 1},
            .memory = static_cast<std::uint8_t*>(memory) + offset,
        };
    }

    [[nodiscard]] tensor reshape(uint32_t new_rows, uint32_t new_cols) const {
        if (static_cast<size_t>(new_rows) * new_cols !=
            static_cast<size_t>(num_elements())) {
            throw std::invalid_argument(
                "tensor::reshape element count mismatch");
        }
        return tensor{
            .type = type,
            .size = size,
            .shape = {new_rows, new_cols},
            .stride = {new_cols, 1},
            .memory = memory,
        };
    }
};

static_assert(std::is_trivially_copyable_v<tensor>);

[[nodiscard]] constexpr tensor make_tensor(
    void* ptr, uint32_t rows, uint32_t cols,
    uint32_t type = dtype::fp16) noexcept {
    const uint32_t bytes = rows * cols * dtype_size(type);
    return tensor{
        .type = type,
        .size = bytes,
        .shape = {rows, cols},
        .stride = {cols, 1},
        .memory = ptr,
    };
}

}  // namespace nanollm