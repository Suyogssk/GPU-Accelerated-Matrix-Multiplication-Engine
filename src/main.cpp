#include "matmul.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using Clock = std::chrono::steady_clock;

matmul::BenchmarkOptions parse_args(int argc, char** argv) {
    matmul::BenchmarkOptions options;
    options.sizes.clear();
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const char* flag) -> std::string {
            if (++i >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
            return argv[i];
        };
        if (arg == "--sizes") {
            const auto list = value("--sizes");
            std::size_t start = 0;
            while (start < list.size()) {
                const auto end = list.find(',', start);
                options.sizes.push_back(std::stoi(list.substr(start, end - start)));
                if (end == std::string::npos) break;
                start = end + 1;
            }
        } else if (arg == "--warmup") options.warmup = std::stoi(value("--warmup"));
        else if (arg == "--iterations") options.iterations = std::stoi(value("--iterations"));
        else if (arg == "--tile") options.tile = std::stoi(value("--tile"));
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: matmul_bench [--sizes 256,512,1024] [--warmup N] [--iterations N] [--tile 16|32]\n";
            std::exit(0);
        } else throw std::invalid_argument("Unknown option: " + arg);
    }
    if (options.sizes.empty()) options.sizes = {256, 512, 1024};
    if (options.warmup < 0 || options.iterations < 1) throw std::invalid_argument("Warmup must be >= 0 and iterations >= 1.");
    if (options.tile != 16 && options.tile != 32) throw std::invalid_argument("Tile must be 16 or 32.");
    for (int n : options.sizes) if (n < 1) throw std::invalid_argument("Matrix sizes must be positive.");
    return options;
}

template <typename F>
double measure_ms(F&& function, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) function();
    const auto start = Clock::now();
    for (int i = 0; i < iterations; ++i) function();
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / iterations;
}

double max_abs_error(const matmul::Matrix& a, const matmul::Matrix& b) {
    double error = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) error = std::max(error, std::abs(static_cast<double>(a[i]) - b[i]));
    return error;
}

double tflops(int n, double ms) {
    return (2.0 * n * n * n) / (ms * 1.0e9);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_args(argc, argv);
        std::cout << "Matrix multiplication benchmark (CPU + CUDA)\n"
                  << "N       CPU ms    GPU naive ms  GPU tiled ms  tiled TFLOP/s  max error  check\n";
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        for (int n : options.sizes) {
            const auto count = static_cast<std::size_t>(n) * n;
            matmul::Matrix a(count), b(count), cpu, naive, tiled;
            std::generate(a.begin(), a.end(), [&] { return distribution(generator); });
            std::generate(b.begin(), b.end(), [&] { return distribution(generator); });

            const double cpu_ms = measure_ms([&] { matmul::multiply_cpu(a, b, cpu, n); }, options.warmup, options.iterations);
            const double naive_ms = measure_ms([&] { matmul::multiply_cuda_naive(a, b, naive, n); }, options.warmup, options.iterations);
            const double tiled_ms = measure_ms([&] { matmul::multiply_cuda_tiled(a, b, tiled, n, options.tile); }, options.warmup, options.iterations);
            const double naive_error = max_abs_error(cpu, naive);
            const double tiled_error = max_abs_error(cpu, tiled);
            const double error = std::max(naive_error, tiled_error);
            const bool valid = error <= 1.0e-3;

            std::cout << std::left << std::setw(8) << n << std::right << std::fixed << std::setprecision(3)
                      << std::setw(9) << cpu_ms << std::setw(15) << naive_ms << std::setw(14) << tiled_ms
                      << std::setw(15) << std::setprecision(4) << tflops(n, tiled_ms)
                      << std::setw(13) << std::scientific << error
                      << std::setw(9) << (valid ? "PASS" : "FAIL") << '\n';
            if (!valid) throw std::runtime_error("CUDA result exceeded the 1e-3 maximum absolute error tolerance.");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
