# GPU Accelerated Matrix Multiplication Engine

A C++ and CUDA starter project that compares a CPU matrix multiplication baseline with two NVIDIA GPU kernels: a direct implementation and a shared-memory tiled implementation.

## Requirements

- CMake 3.24 or newer
- NVIDIA CUDA Toolkit (CUDA 12.1 or newer recommended)
- A CUDA capable NVIDIA GPU and a compatible Visual Studio C++ toolchain on Windows

## Build

Preferred (CMake):

```powershell
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release
```

On Windows, `.\build.ps1` uses CMake when available. If CMake is not installed but the CUDA Toolkit is, it compiles directly with `nvcc` using the installed NVIDIA GPU's compute capability. You can pass `-Architecture 86` to select `sm_86` manually.

## Run

```powershell
.\build\matmul_bench.exe
.\build\matmul_bench.exe --sizes 128,256,512 --warmup 2 --iterations 10 --tile 16
```

With the CMake Visual Studio generator, the executable is under `build\Release` instead.

The benchmark uses deterministic random inputs, checks the tiled GPU result against the CPU result, and reports average wall-clock runtime plus tiled-kernel throughput. GPU timings include allocation and host/device copies, so they represent end-to-end calls rather than kernel-only time. The CPU implementation is a straightforward row-major baseline.

