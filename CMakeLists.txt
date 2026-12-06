cmake_minimum_required(VERSION 3.28)
project(nanollm LANGUAGES CXX CUDA)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)


set(fmt_DIR "/home/zhr/miniconda3/pkgs/fmt-12.1.0-h44f220b_0/lib/cmake/fmt" CACHE PATH "" FORCE)
find_package(fmt REQUIRED CONFIG NO_DEFAULT_PATH)


add_library(nanollm STATIC
    src/gguf_loader.cpp
    src/tokenizer.cpp
    src/models/model_qwen3.cpp
    src/kernel.cu
    src/matmul.cu
    src/flashattn.cu)

target_include_directories(nanollm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nanollm PUBLIC fmt::fmt CUDA::cudart)
target_compile_options(nanollm PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>)

option(NANOLLM_BUILD_CLI "Build nanollm-cli" ON)
if (NANOLLM_BUILD_CLI)
    add_executable(nanollm-cli src/nanollm-cli.cpp)
    target_link_libraries(nanollm-cli PRIVATE nanollm)
endif()