#include "matmul.hpp"

namespace matmul {

void multiply_cpu(const Matrix& a, const Matrix& b, Matrix& c, int n) {
    c.assign(static_cast<std::size_t>(n) * n, 0.0f);
    for (int row = 0; row < n; ++row) {
        for (int k = 0; k < n; ++k) {
            const float value = a[static_cast<std::size_t>(row) * n + k];
            for (int col = 0; col < n; ++col) {
                c[static_cast<std::size_t>(row) * n + col] +=
                    value * b[static_cast<std::size_t>(k) * n + col];
            }
        }
    }
}

} // namespace matmul
