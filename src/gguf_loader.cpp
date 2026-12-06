#include "../include/gguf_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nanollm {

namespace {

constexpr uint32_t k_gguf_magic = 0x46554747u;  // "GGUF" (little-endian)

struct binary_reader {
    const std::uint8_t* begin = nullptr;
    const std::uint8_t* cur = nullptr;
    const std::uint8_t* end = nullptr;

    [[nodiscard]] size_t offset() const noexcept {
        return static_cast<size_t>(cur - begin);
    }

    [[nodiscard]] size_t remaining() const noexcept {
        return static_cast<size_t>(end - cur);
    }

    [[nodiscard]] const void* current() const noexcept { return cur; }

    void skip(size_t bytes) {
        if (bytes > remaining()) {
            throw std::runtime_error("unexpected end of GGUF file");
        }
        cur += bytes;
    }

    template <typename T>
    [[nodiscard]] T read() {
        static_assert(std::is_trivially_copyable_v<T>);
        if (sizeof(T) > remaining()) {
            throw std::runtime_error("unexpected end of GGUF file");
        }
        T val{};
        std::memcpy(&val, cur, sizeof(T));
        cur += sizeof(T);
        return val;
    }

    [[nodiscard]] std::string_view read_string() {
        const uint64_t len = read<uint64_t>();
        if (len > remaining()) {
            throw std::runtime_error("GGUF string exceeds file bounds");
        }
        const auto* ptr = reinterpret_cast<const char*>(cur);
        cur += static_cast<size_t>(len);
        return std::string_view(ptr, static_cast<size_t>(len));
    }
};

constexpr size_t gguf_scalar_size(gguf_type type) noexcept {
    switch (type) {
        case gguf_type::uint8:
        case gguf_type::int8:
        case gguf_type::bool_:
            return 1;
        case gguf_type::uint16:
        case gguf_type::int16:
            return 2;
        case gguf_type::uint32:
        case gguf_type::int32:
        case gguf_type::float32:
            return 4;
        case gguf_type::uint64:
        case gguf_type::int64:
        case gguf_type::float64:
            return 8;
        default:
            return 0;
    }
}

constexpr size_t ggml_type_size(ggml_type type) noexcept {
    switch (type) {
        case ggml_type::f32:
            return 4;
        case ggml_type::f16:
        case ggml_type::bf16:
            return 2;
        default:
            return 0;
    }
}

constexpr size_t align_up(size_t n, uint32_t alignment) noexcept {
    const size_t mask = static_cast<size_t>(alignment) - 1;
    return (n + mask) & ~mask;
}

void skip_gguf_value(binary_reader& reader, gguf_type type) {
    if (type == gguf_type::string) {
        (void)reader.read_string();
        return;
    }
    if (type == gguf_type::array) {
        const auto elem_type = static_cast<gguf_type>(reader.read<uint32_t>());
        const uint64_t count = reader.read<uint64_t>();
        const size_t elem_size = gguf_scalar_size(elem_type);
        if (elem_size > 0) {
            if (count > reader.remaining() / elem_size) {
                throw std::runtime_error("GGUF array exceeds file bounds");
            }
            reader.skip(static_cast<size_t>(count) * elem_size);
        } else if (elem_type == gguf_type::string ||
                   elem_type == gguf_type::array) {
            for (uint64_t i = 0; i < count; ++i) {
                skip_gguf_value(reader, elem_type);
            }
        } else {
            throw std::runtime_error("unsupported GGUF array element type");
        }
        return;
    }
    const size_t sz = gguf_scalar_size(type);
    if (sz == 0) {
        throw std::runtime_error("unsupported GGUF metadata type");
    }
    reader.skip(sz);
}

template <typename T>
constexpr gguf_type cpp_to_gguf_type() noexcept {
    if constexpr (std::is_same_v<T, uint8_t>) {
        return gguf_type::uint8;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return gguf_type::int8;
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        return gguf_type::uint16;
    } else if constexpr (std::is_same_v<T, int16_t>) {
        return gguf_type::int16;
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        return gguf_type::uint32;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return gguf_type::int32;
    } else if constexpr (std::is_same_v<T, float>) {
        return gguf_type::float32;
    } else if constexpr (std::is_same_v<T, bool>) {
        return gguf_type::bool_;
    } else if constexpr (std::is_same_v<T, uint64_t>) {
        return gguf_type::uint64;
    } else if constexpr (std::is_same_v<T, int64_t>) {
        return gguf_type::int64;
    } else if constexpr (std::is_same_v<T, double>) {
        return gguf_type::float64;
    } else if constexpr (std::is_same_v<T, std::string_view>) {
        return gguf_type::string;
    } else {
        static_assert(!sizeof(T), "unsupported GGUF metadata C++ type");
    }
}

void validate_tensor_shape(std::string_view name, const gguf_tensor_info& info,
                           const tensor& dst) {
    if (info.n_dims == 1) {
        if (dst.shape[0] != 1 || dst.shape[1] != info.shape[0]) {
            throw std::runtime_error("1D tensor shape mismatch for '" +
                                     std::string(name) + "'");
        }
        return;
    }
    if (info.n_dims == 2) {
        // GGUF 维度顺序为 [cols, rows]，tensor 为 [rows, cols]
        if (info.shape[0] != dst.shape[1] || info.shape[1] != dst.shape[0]) {
            throw std::runtime_error("2D tensor shape mismatch for '" +
                                     std::string(name) + "'");
        }
        return;
    }
    throw std::runtime_error("unsupported tensor rank for '" +
                             std::string(name) + "'");
}

void cuda_copy_h2d(void* dst, const void* src, size_t bytes,
                   std::string_view name) {
    const cudaError_t err = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        throw std::runtime_error("cudaMemcpy failed for tensor '" +
                                 std::string(name) +
                                 "': " + cudaGetErrorString(err));
    }
}

}  // namespace

gguf_loader::gguf_loader(const std::filesystem::path& path) {
    open_mapping(path);
    try {
        parse_file();
    } catch (...) {
        close_mapping();
        throw;
    }
}

gguf_loader::~gguf_loader() { close_mapping(); }

gguf_loader::gguf_loader(gguf_loader&& other) noexcept
#ifdef _WIN32
    : file_handle_(std::exchange(other.file_handle_, nullptr)),
      mapping_handle_(std::exchange(other.mapping_handle_, nullptr)),
#else
    : fd_(std::exchange(other.fd_, -1)),
#endif
      mapped_data_(std::exchange(other.mapped_data_, nullptr)),
      file_size_(std::exchange(other.file_size_, 0)),
      version_(std::exchange(other.version_, 0)),
      alignment_(std::exchange(other.alignment_, 32)),
      meta_(std::move(other.meta_)),
      tensors_(std::move(other.tensors_)) {
}

gguf_loader& gguf_loader::operator=(gguf_loader&& other) noexcept {
    if (this != &other) {
        close_mapping();
#ifdef _WIN32
        file_handle_ = std::exchange(other.file_handle_, nullptr);
        mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
        mapped_data_ = std::exchange(other.mapped_data_, nullptr);
        file_size_ = std::exchange(other.file_size_, 0);
        version_ = std::exchange(other.version_, 0);
        alignment_ = std::exchange(other.alignment_, 32);
        meta_ = std::move(other.meta_);
        tensors_ = std::move(other.tensors_);
    }
    return *this;
}

void gguf_loader::open_mapping(const std::filesystem::path& path) {
#ifdef _WIN32
    HANDLE fh =
        CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("failed to open GGUF file: " + path.string());
    }
    file_handle_ = fh;

    LARGE_INTEGER size_li{};
    if (!GetFileSizeEx(fh, &size_li) || size_li.QuadPart <= 0) {
        close_mapping();
        throw std::runtime_error("invalid GGUF file size: " + path.string());
    }
    file_size_ = static_cast<size_t>(size_li.QuadPart);

    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mh == nullptr) {
        close_mapping();
        throw std::runtime_error("CreateFileMappingW failed: " + path.string());
    }
    mapping_handle_ = mh;

    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        close_mapping();
        throw std::runtime_error("MapViewOfFile failed: " + path.string());
    }
    mapped_data_ = view;
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("failed to open GGUF file: " + path.string());
    }

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
        close_mapping();
        throw std::runtime_error("invalid GGUF file size: " + path.string());
    }
    file_size_ = static_cast<size_t>(st.st_size);

    void* view = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (view == MAP_FAILED) {
        close_mapping();
        throw std::runtime_error("mmap failed: " + path.string());
    }
    mapped_data_ = view;
#endif
}

void gguf_loader::close_mapping() noexcept {
#ifdef _WIN32
    if (mapped_data_ != nullptr) {
        UnmapViewOfFile(mapped_data_);
        mapped_data_ = nullptr;
    }
    if (mapping_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mapped_data_ != nullptr) {
        ::munmap(mapped_data_, file_size_);
        mapped_data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    file_size_ = 0;
}

void gguf_loader::parse_file() {
    const auto* base = static_cast<const std::uint8_t*>(mapped_data_);
    binary_reader reader{base, base, base + file_size_};

    // 1. 解析文件头
    const uint32_t magic = reader.read<uint32_t>();
    if (magic != k_gguf_magic) {
        throw std::runtime_error("invalid GGUF magic header");
    }

    version_ = reader.read<uint32_t>();
    if (version_ < 2 || version_ > 3) {
        throw std::runtime_error("unsupported GGUF version: " +
                                 std::to_string(version_));
    }

    const uint64_t tensor_count = reader.read<uint64_t>();
    const uint64_t kv_count = reader.read<uint64_t>();

    if (kv_count > reader.remaining() / 12) {
        throw std::runtime_error("invalid GGUF metadata count");
    }
    meta_.reserve(static_cast<size_t>(kv_count));

    // 2. 解析元数据 KV 区
    for (uint64_t i = 0; i < kv_count; ++i) {
        const std::string_view key = reader.read_string();
        const auto type = static_cast<gguf_type>(reader.read<uint32_t>());

        gguf_meta_value val{};
        val.type = type;

        if (type == gguf_type::array) {
            val.elem_type = static_cast<gguf_type>(reader.read<uint32_t>());
            val.count = reader.read<uint64_t>();
            val.data = reader.current();

            const size_t elem_size = gguf_scalar_size(val.elem_type);
            if (elem_size > 0) {
                if (val.count > reader.remaining() / elem_size) {
                    throw std::runtime_error("GGUF array exceeds file bounds");
                }
                reader.skip(static_cast<size_t>(val.count) * elem_size);
            } else if (val.elem_type == gguf_type::string ||
                       val.elem_type == gguf_type::array) {
                for (uint64_t j = 0; j < val.count; ++j) {
                    skip_gguf_value(reader, val.elem_type);
                }
            } else {
                throw std::runtime_error("unsupported GGUF array element type");
            }
        } else if (type == gguf_type::string) {
            val.elem_type = gguf_type::string;
            val.count = 1;
            val.data = reader.current();
            (void)reader.read_string();
        } else {
            const size_t sz = gguf_scalar_size(type);
            if (sz == 0) {
                throw std::runtime_error("unsupported GGUF metadata type");
            }
            val.elem_type = type;
            val.count = 1;
            val.data = reader.current();
            reader.skip(sz);
        }

        meta_.emplace(key, val);
    }

    if (has_meta("general.alignment")) {
        const uint32_t custom_align = get_meta<uint32_t>("general.alignment");
        if (custom_align == 0 || (custom_align & (custom_align - 1)) != 0) {
            throw std::runtime_error("invalid general.alignment value in GGUF");
        }
        alignment_ = custom_align;
    }

    // 3. 解析张量索引区
    if (tensor_count > reader.remaining() / 24) {
        throw std::runtime_error("invalid GGUF tensor count");
    }

    struct pending_tensor {
        std::string_view name;
        gguf_tensor_info info;
        uint64_t rel_offset;
    };

    std::vector<pending_tensor> pending;
    pending.reserve(static_cast<size_t>(tensor_count));

    for (uint64_t i = 0; i < tensor_count; ++i) {
        const std::string_view name = reader.read_string();
        const uint32_t n_dims = reader.read<uint32_t>();
        if (n_dims == 0 || n_dims > 4) {
            throw std::runtime_error("invalid tensor rank for '" +
                                     std::string(name) + "'");
        }

        gguf_tensor_info info{};
        info.n_dims = n_dims;

        uint64_t num_elements = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            const uint64_t dim = reader.read<uint64_t>();
            info.shape[d] = dim;
            if (dim > 0 && num_elements > std::numeric_limits<uint64_t>::max() / dim) {
                throw std::runtime_error("tensor element count overflow for '" +
                                         std::string(name) + "'");
            }
            num_elements *= dim;
        }

        info.type = static_cast<ggml_type>(reader.read<uint32_t>());
        const uint64_t rel_offset = reader.read<uint64_t>();

        const size_t elem_size = ggml_type_size(info.type);
        if (elem_size > 0) {
            if (num_elements > std::numeric_limits<size_t>::max() / elem_size) {
                throw std::runtime_error("tensor byte size overflow for '" +
                                         std::string(name) + "'");
            }
            info.byte_size = static_cast<size_t>(num_elements) * elem_size;
        }

        pending.push_back(pending_tensor{name, info, rel_offset});
    }

    // 4. 计算对齐后的权重数据区起点，回填每个张量的绝对指针
    const size_t data_base_offset = align_up(reader.offset(), alignment_);
    if (data_base_offset > file_size_) {
        throw std::runtime_error("GGUF tensor data offset exceeds file size");
    }

    tensors_.reserve(pending.size());
    for (auto& item : pending) {
        if (item.rel_offset > file_size_ - data_base_offset) {
            throw std::runtime_error("tensor data offset out of bounds for '" +
                                     std::string(item.name) + "'");
        }
        const size_t abs_offset =
            data_base_offset + static_cast<size_t>(item.rel_offset);
        if (item.info.byte_size > file_size_ - abs_offset) {
            throw std::runtime_error("tensor data size out of bounds for '" +
                                     std::string(item.name) + "'");
        }
        item.info.data = base + abs_offset;
        tensors_.emplace(item.name, item.info);
    }
}

bool gguf_loader::has_meta(std::string_view key) const noexcept {
    return meta_.find(key) != meta_.end();
}

template <typename T>
T gguf_loader::get_meta(std::string_view key) const {
    const auto it = meta_.find(key);
    if (it == meta_.end()) {
        throw std::out_of_range("missing GGUF metadata key: " +
                                std::string(key));
    }

    const gguf_meta_value& val = it->second;
    constexpr gguf_type expected = cpp_to_gguf_type<T>();
    if (val.type != expected) {
        throw std::runtime_error("GGUF metadata type mismatch for key: " +
                                 std::string(key));
    }

    if constexpr (std::is_same_v<T, std::string_view>) {
        const auto* ptr = static_cast<const std::uint8_t*>(val.data);
        uint64_t len = 0;
        std::memcpy(&len, ptr, sizeof(uint64_t));
        return std::string_view(reinterpret_cast<const char*>(ptr + 8),
                                static_cast<size_t>(len));
    } else if constexpr (std::is_same_v<T, bool>) {
        uint8_t raw = 0;
        std::memcpy(&raw, val.data, sizeof(uint8_t));
        return raw != 0;
    } else {
        T out{};
        std::memcpy(&out, val.data, sizeof(T));
        return out;
    }
}

template <typename T>
T gguf_loader::get_meta_or(std::string_view key, T default_val) const {
    if (!has_meta(key)) {
        return default_val;
    }
    return get_meta<T>(key);
}

template <typename T>
std::span<const T> gguf_loader::get_meta_array(std::string_view key) const {
    const auto it = meta_.find(key);
    if (it == meta_.end()) {
        throw std::out_of_range("missing GGUF metadata key: " +
                                std::string(key));
    }

    const gguf_meta_value& val = it->second;
    constexpr gguf_type expected = cpp_to_gguf_type<T>();
    if (val.type != gguf_type::array || val.elem_type != expected) {
        throw std::runtime_error("GGUF metadata array type mismatch for key: " +
                                 std::string(key));
    }

    if (val.count == 0) {
        return {};
    }
    return std::span<const T>(static_cast<const T*>(val.data),
                              static_cast<size_t>(val.count));
}

std::vector<std::string_view> gguf_loader::get_meta_string_array(
    std::string_view key) const {
    const auto it = meta_.find(key);
    if (it == meta_.end()) {
        throw std::out_of_range("missing GGUF metadata key: " +
                                std::string(key));
    }

    const gguf_meta_value& val = it->second;
    if (val.type != gguf_type::array || val.elem_type != gguf_type::string) {
        throw std::runtime_error(
            "GGUF metadata string array type mismatch for key: " +
            std::string(key));
    }

    std::vector<std::string_view> result;
    result.reserve(static_cast<size_t>(val.count));

    const auto* cur = static_cast<const std::uint8_t*>(val.data);
    for (uint64_t i = 0; i < val.count; ++i) {
        uint64_t len = 0;
        std::memcpy(&len, cur, sizeof(uint64_t));
        cur += sizeof(uint64_t);
        result.emplace_back(reinterpret_cast<const char*>(cur),
                            static_cast<size_t>(len));
        cur += static_cast<size_t>(len);
    }
    return result;
}

bool gguf_loader::has_tensor(std::string_view name) const noexcept {
    return tensors_.find(name) != tensors_.end();
}

const gguf_tensor_info& gguf_loader::get_tensor_info(
    std::string_view name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::out_of_range("missing GGUF tensor: " + std::string(name));
    }
    return it->second;
}

void gguf_loader::load_tensor_cuda(std::string_view name, tensor& dst) const {
    if (dst.memory == nullptr || dst.size == 0) {
        throw std::invalid_argument(
            "destination tensor is not allocated for '" + std::string(name) +
            "'");
    }

    const gguf_tensor_info& info = get_tensor_info(name);
    validate_tensor_shape(name, info, dst);

    // 1. 类型一致：直接从映射内存拷入 GPU 显存
    const bool direct_match =
        (info.type == ggml_type::f32 && dst.type == dtype::fp32) ||
        (info.type == ggml_type::f16 && dst.type == dtype::fp16) ||
        (info.type == ggml_type::bf16 && dst.type == dtype::bf16);

    if (direct_match) {
        if (info.byte_size != dst.size) {
            throw std::runtime_error("tensor byte size mismatch for '" +
                                     std::string(name) + "'");
        }
        cuda_copy_h2d(dst.memory, info.data, dst.size, name);
        return;
    }

    const size_t n = static_cast<size_t>(dst.num_elements());
    const auto* src_bytes = static_cast<const std::uint8_t*>(info.data);

    // 2. F32 -> FP16（常见于一维归一化权重加载到 FP16 引擎）
    if (info.type == ggml_type::f32 && dst.type == dtype::fp16) {
        if (info.byte_size != n * sizeof(float) ||
            dst.size != n * sizeof(__half)) {
            throw std::runtime_error("tensor F32->FP16 size mismatch for '" +
                                     std::string(name) + "'");
        }

        std::vector<__half> tmp(n);
        for (size_t i = 0; i < n; ++i) {
            float f = 0.0f;
            std::memcpy(&f, src_bytes + i * sizeof(float), sizeof(float));
            tmp[i] = __float2half(f);
        }
        cuda_copy_h2d(dst.memory, tmp.data(), dst.size, name);
        return;
    }

    // 3. BF16 -> FP16（将 BF16 GGUF 权重加载到 FP16 引擎）
    if (info.type == ggml_type::bf16 && dst.type == dtype::fp16) {
        if (info.byte_size != n * sizeof(uint16_t) ||
            dst.size != n * sizeof(__half)) {
            throw std::runtime_error("tensor BF16->FP16 size mismatch for '" +
                                     std::string(name) + "'");
        }

        std::vector<__half> tmp(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t bf16_bits = 0;
            std::memcpy(&bf16_bits, src_bytes + i * sizeof(uint16_t),
                        sizeof(uint16_t));
            const uint32_t f32_bits = static_cast<uint32_t>(bf16_bits) << 16;
            float f = 0.0f;
            std::memcpy(&f, &f32_bits, sizeof(float));
            tmp[i] = __float2half(f);
        }
        cuda_copy_h2d(dst.memory, tmp.data(), dst.size, name);
        return;
    }

    // 4. F32 -> BF16（常见于一维归一化权重加载到 BF16 引擎）
    if (info.type == ggml_type::f32 && dst.type == dtype::bf16) {
        if (info.byte_size != n * sizeof(float) ||
            dst.size != n * sizeof(__nv_bfloat16)) {
            throw std::runtime_error("tensor F32->BF16 size mismatch for '" +
                                     std::string(name) + "'");
        }

        std::vector<__nv_bfloat16> tmp(n);
        for (size_t i = 0; i < n; ++i) {
            float f = 0.0f;
            std::memcpy(&f, src_bytes + i * sizeof(float), sizeof(float));
            tmp[i] = __float2bfloat16(f);
        }
        cuda_copy_h2d(dst.memory, tmp.data(), dst.size, name);
        return;
    }

    throw std::runtime_error(
        "unsupported GGUF-to-tensor dtype conversion for '" +
        std::string(name) + "'");
}

// 显式模板实例化，覆盖 GGUF 支持的所有标量与数组类型
#define NANOLLM_INSTANTIATE_GGUF_META(T)                         \
    template T gguf_loader::get_meta<T>(std::string_view) const; \
    template T gguf_loader::get_meta_or<T>(std::string_view, T) const;

#define NANOLLM_INSTANTIATE_GGUF_ARRAY(T)                       \
    template std::span<const T> gguf_loader::get_meta_array<T>( \
        std::string_view) const;

NANOLLM_INSTANTIATE_GGUF_META(uint8_t)
NANOLLM_INSTANTIATE_GGUF_META(int8_t)
NANOLLM_INSTANTIATE_GGUF_META(uint16_t)
NANOLLM_INSTANTIATE_GGUF_META(int16_t)
NANOLLM_INSTANTIATE_GGUF_META(uint32_t)
NANOLLM_INSTANTIATE_GGUF_META(int32_t)
NANOLLM_INSTANTIATE_GGUF_META(float)
NANOLLM_INSTANTIATE_GGUF_META(bool)
NANOLLM_INSTANTIATE_GGUF_META(uint64_t)
NANOLLM_INSTANTIATE_GGUF_META(int64_t)
NANOLLM_INSTANTIATE_GGUF_META(double)
NANOLLM_INSTANTIATE_GGUF_META(std::string_view)

NANOLLM_INSTANTIATE_GGUF_ARRAY(uint8_t)
NANOLLM_INSTANTIATE_GGUF_ARRAY(int8_t)
NANOLLM_INSTANTIATE_GGUF_ARRAY(uint16_t)
NANOLLM_INSTANTIATE_GGUF_ARRAY(int16_t)
NANOLLM_INSTANTIATE_GGUF_ARRAY(uint32_t)
NANOLLM_INSTANTIATE_GGUF_ARRAY(int32_t)
NANOLLM_INSTANTIATE_GGUF_ARRAY(float)
NANOLLM_INSTANTIATE_GGUF_ARRAY(bool)
NANOLLM_INSTANTIATE_GGUF_ARRAY(uint64_t)
NANOLLM_INSTANTIATE_GGUF_ARRAY(int64_t)
NANOLLM_INSTANTIATE_GGUF_ARRAY(double)

#undef NANOLLM_INSTANTIATE_GGUF_META
#undef NANOLLM_INSTANTIATE_GGUF_ARRAY

}  // namespace nanollm