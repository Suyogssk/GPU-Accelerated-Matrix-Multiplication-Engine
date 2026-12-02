#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace matmul {

using Matrix = std::vector<float>;

struct BenchmarkOptions {
    std::vector<int> sizes{256, 512, 1024};
    int warmup{1};
    int iterations{5};
    int tile{16};
};

void multiply_cpu(const Matrix& a, const Matrix& b, Matrix& c, int n);
void multiply_cuda_naive(const Matrix& a, const Matrix& b, Matrix& c, int n);
void multiply_cuda_tiled(const Matrix& a, const Matrix& b, Matrix& c, int n, int tile);

} // namespace matmul
