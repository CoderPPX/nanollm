#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "tensor.hpp"

namespace nanollm {

// GGUF v3 元数据值类型
enum class gguf_type : uint32_t {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

// 当前引擎支持的非量化权重格式
enum class ggml_type : uint32_t {
    f32 = 0,
    f16 = 1,
    bf16 = 30,
};

struct gguf_meta_value {
    gguf_type type;
    gguf_type elem_type;  // 仅当 type == gguf_type::array 时有效
    uint64_t count;       // 标量与字符串为 1，数组为元素个数
    const void* data;     // 指向映射内存中的值起始位置
};

struct gguf_tensor_info {
    uint32_t n_dims;
    uint64_t shape[4];  // 遵循 GGUF 原生顺序：shape[0]
                        // 为最内层（列数），shape[1] 为行数
    ggml_type type;
    size_t byte_size;
    const void* data;  // 指向映射内存中的权重数据起始位置
};

class gguf_loader {
public:
    explicit gguf_loader(const std::filesystem::path& path);
    ~gguf_loader();

    gguf_loader(const gguf_loader&) = delete;
    gguf_loader& operator=(const gguf_loader&) = delete;
    gguf_loader(gguf_loader&& other) noexcept;
    gguf_loader& operator=(gguf_loader&& other) noexcept;

    // 文件级只读信息
    [[nodiscard]] uint32_t version() const noexcept { return version_; }
    [[nodiscard]] uint32_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] size_t file_size() const noexcept { return file_size_; }
    [[nodiscard]] size_t meta_count() const noexcept { return meta_.size(); }
    [[nodiscard]] size_t tensor_count() const noexcept {
        return tensors_.size();
    }

    // 元数据查询接口（键不存在或类型不匹配时抛异常）
    [[nodiscard]] bool has_meta(std::string_view key) const noexcept;

    // 支持标量类型与 std::string_view
    template <typename T>
    [[nodiscard]] T get_meta(std::string_view key) const;

    template <typename T>
    [[nodiscard]] T get_meta_or(std::string_view key, T default_val) const;

    // 零拷贝读取定长数值数组（不支持字符串数组）
    template <typename T>
    [[nodiscard]] std::span<const T> get_meta_array(std::string_view key) const;

    // 读取字符串数组（如
    // tokenizer.ggml.tokens、merges），返回指向映射区的视图列表
    [[nodiscard]] std::vector<std::string_view> get_meta_string_array(
        std::string_view key) const;

    // 张量查询与权重加载接口
    [[nodiscard]] bool has_tensor(std::string_view name) const noexcept;

    [[nodiscard]] const gguf_tensor_info& get_tensor_info(
        std::string_view name) const;

    // 校验张量形状（兼容 GGUF 维度倒序与 1D 归一化权重），并将数据拷入
    // dst.memory 指向的显存 若源数据为 F32 且目标为
    // FP16，内部自动在主机端转换后再拷贝
    void load_tensor_cuda(std::string_view name, tensor& dst) const;

private:
    void open_mapping(const std::filesystem::path& path);
    void close_mapping() noexcept;
    void parse_file();

#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif

    void* mapped_data_ = nullptr;
    size_t file_size_ = 0;

    uint32_t version_ = 0;
    uint32_t alignment_ = 32;

    std::unordered_map<std::string_view, gguf_meta_value> meta_;
    std::unordered_map<std::string_view, gguf_tensor_info> tensors_;
};

}  // namespace nanollm