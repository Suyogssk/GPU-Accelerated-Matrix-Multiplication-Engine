cmake_minimum_required(VERSION 3.24)
project(matrix_multiply_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(MATMUL_ENABLE_CUDA "Build CUDA implementations" ON)
if(NOT MATMUL_ENABLE_CUDA)
    message(FATAL_ERROR "This starter project currently requires CUDA. Configure with a CUDA Toolkit installed and MATMUL_ENABLE_CUDA=ON.")
endif()

add_executable(matmul_bench
    src/main.cpp
    src/cpu.cpp
    src/cuda_kernels.cu
)
target_include_directories(matmul_bench PRIVATE include)
set_target_properties(matmul_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "native"
)

if(MSVC)
    target_compile_options(matmul_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    target_compile_options(matmul_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
endif()
