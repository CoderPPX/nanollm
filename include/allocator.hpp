#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tensor.hpp"

namespace nanollm {

class allocator {
public:
    static constexpr size_t default_alignment = 256;

    allocator() = default;

    ~allocator() {
        if (base_ptr != nullptr) {
            cudaFree(base_ptr);
        }
    }

    allocator(const allocator&) = delete;
    allocator& operator=(const allocator&) = delete;

    allocator(allocator&& other) noexcept
        : entries(std::move(other.entries)),
          base_ptr(std::exchange(other.base_ptr, nullptr)),
          total_bytes_(std::exchange(other.total_bytes_, 0)) {}

    allocator& operator=(allocator&& other) noexcept {
        if (this != &other) {
            if (base_ptr != nullptr) {
                cudaFree(base_ptr);
            }
            entries = std::move(other.entries);
            base_ptr = std::exchange(other.base_ptr, nullptr);
            total_bytes_ = std::exchange(other.total_bytes_, 0);
        }
        return *this;
    }

    void alloc(tensor& t) {
        if (base_ptr != nullptr) {
            throw std::logic_error(
                "allocator::alloc cannot be called after commit");
        }
        if (t.size == 0) {
            throw std::invalid_argument(
                "allocator::alloc requires tensor with non-zero size");
        }

        const size_t aligned_offset = align_up(total_bytes_);
        entries.push_back(entry{
            .target = &t,
            .offset = aligned_offset,
        });
        total_bytes_ = aligned_offset + t.size;
    }

    void commit() {
        if (base_ptr != nullptr) {
            throw std::logic_error("allocator::commit has already been called");
        }

        if (total_bytes_ == 0) {
            entries.clear();
            return;
        }

        total_bytes_ = align_up(total_bytes_);
        if (cudaMalloc(&base_ptr, total_bytes_) != cudaSuccess) {
            throw std::runtime_error("cudaMalloc failed in allocator::commit");
        }

        auto* base = static_cast<std::uint8_t*>(base_ptr);
        for (const auto& e : entries) {
            e.target->memory = base + e.offset;
        }

        entries.clear();
        entries.shrink_to_fit();
    }

    [[nodiscard]] size_t total_bytes() const noexcept { return total_bytes_; }

private:
    struct entry {
        tensor* target;
        size_t offset;
    };

    static constexpr size_t align_up(
        size_t n, size_t align = default_alignment) noexcept {
        return (n + align - 1) & ~(align - 1);
    }

    std::vector<entry> entries;
    void* base_ptr = nullptr;
    size_t total_bytes_ = 0;
};

}  // namespace nanollm