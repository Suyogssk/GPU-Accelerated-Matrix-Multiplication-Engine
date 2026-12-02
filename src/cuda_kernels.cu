#include "matmul.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace matmul {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

__global__ void matmul_naive_kernel(const float* a, const float* b, float* c, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[row * n + k] * b[k * n + col];
    }
    c[row * n + col] = sum;
}

template <int Tile>
__global__ void matmul_tiled_kernel(const float* a, const float* b, float* c, int n) {
    __shared__ float a_tile[Tile][Tile];
    __shared__ float b_tile[Tile][Tile];

    const int row = blockIdx.y * Tile + threadIdx.y;
    const int col = blockIdx.x * Tile + threadIdx.x;
    float sum = 0.0f;
    const int phases = (n + Tile - 1) / Tile;

    for (int phase = 0; phase < phases; ++phase) {
        const int a_col = phase * Tile + threadIdx.x;
        const int b_row = phase * Tile + threadIdx.y;
        a_tile[threadIdx.y][threadIdx.x] = (row < n && a_col < n) ? a[row * n + a_col] : 0.0f;
        b_tile[threadIdx.y][threadIdx.x] = (b_row < n && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < Tile; ++k) sum += a_tile[threadIdx.y][k] * b_tile[k][threadIdx.x];
        __syncthreads();
    }

    if (row < n && col < n) c[row * n + col] = sum;
}

void run_kernel(const Matrix& a, const Matrix& b, Matrix& c, int n, int tile, bool tiled) {
    if (n <= 0 || static_cast<std::size_t>(n) * n != a.size() || a.size() != b.size())
        throw std::invalid_argument("Matrices must be equally sized square matrices with n > 0.");
    c.resize(a.size());

    float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
    const std::size_t bytes = a.size() * sizeof(float);
    check_cuda(cudaMalloc(&device_a, bytes), "cudaMalloc(a)");
    try {
        check_cuda(cudaMalloc(&device_b, bytes), "cudaMalloc(b)");
        check_cuda(cudaMalloc(&device_c, bytes), "cudaMalloc(c)");
        check_cuda(cudaMemcpy(device_a, a.data(), bytes, cudaMemcpyHostToDevice), "copy a to GPU");
        check_cuda(cudaMemcpy(device_b, b.data(), bytes, cudaMemcpyHostToDevice), "copy b to GPU");

        const dim3 block(static_cast<unsigned>(tile), static_cast<unsigned>(tile));
        const dim3 grid((n + tile - 1) / tile, (n + tile - 1) / tile);
        if (tiled) {
            if (tile == 16) matmul_tiled_kernel<16><<<grid, block>>>(device_a, device_b, device_c, n);
            else if (tile == 32) matmul_tiled_kernel<32><<<grid, block>>>(device_a, device_b, device_c, n);
            else throw std::invalid_argument("Tile size must be 16 or 32.");
        } else {
            matmul_naive_kernel<<<grid, block>>>(device_a, device_b, device_c, n);
        }
        check_cuda(cudaGetLastError(), "launch matrix multiplication kernel");
        check_cuda(cudaDeviceSynchronize(), "synchronize GPU");
        check_cuda(cudaMemcpy(c.data(), device_c, bytes, cudaMemcpyDeviceToHost), "copy result to CPU");
        cudaFree(device_c);
        cudaFree(device_b);
        cudaFree(device_a);
    } catch (...) {
        if (device_c) cudaFree(device_c);
        if (device_b) cudaFree(device_b);
        if (device_a) cudaFree(device_a);
        throw;
    }
}

} // namespace

void multiply_cuda_naive(const Matrix& a, const Matrix& b, Matrix& c, int n) {
    run_kernel(a, b, c, n, 16, false);
}

void multiply_cuda_tiled(const Matrix& a, const Matrix& b, Matrix& c, int n, int tile) {
    run_kernel(a, b, c, n, tile, true);
}

} // namespace matmul
