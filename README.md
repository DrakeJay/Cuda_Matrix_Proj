# CUDA Matrix Multiplication Benchmark

## Overview

Three implementations of dense matrix multiplication, benchmarked across matrix sizes from 256×256 to 4096×4096:

| File | Implementation | Key Idea |
|------|---------------|----------|
| `serial_matmul.h` | CPU serial triple-loop | Baseline (one painter, one room) |
| `naive_matmul.cu` | Naive CUDA kernel | One thread per element, global memory only (1000 cashiers, one stockroom) |
| `tiled_matmul.cu` | Tiled CUDA kernel | Shared memory tiles reduce global reads by T× (department carts) |
| `main.cu` | Benchmark driver | Runs everything, verifies correctness, prints results |

## Quick Start

```bash
# 1. Edit Makefile: set ARCH to your GPU's compute capability
#    (e.g., sm_75 for RTX 2080, sm_86 for RTX 3080, sm_89 for RTX 4090)

# 2. Build
make

# 3. Run
./matmul_bench

# 4. (Optional) Profile with Nsight Compute
make profile
```

## What It Measures

1. **Execution time** (ms) for serial, naive CUDA, and tiled CUDA (T=16)
2. **Speedup** over serial baseline
3. **GFLOPS** (effective floating-point throughput)
4. **Tile size comparison** (8×8, 16×16, 32×32) at N=2048
5. **PCIe transfer overhead** (host ↔ device data movement)

## Output

The program prints three formatted tables:
- Main benchmark results (time, speedup, GFLOPS for each N)
- Tile size comparison (which tile size wins and why)
- PCIe transfer overhead (when data movement becomes the bottleneck)

## Generating Report Figures

After running the benchmark, plug your numbers into `generate_figures.py`:

```bash
# 1. Open generate_figures.py
# 2. Replace the placeholder values in the "YOUR DATA HERE" section
# 3. Run:
python3 generate_figures.py

# Output: figures/ directory with 5 PNGs ready to embed in the report
```

Requires: `matplotlib` and `numpy` (`pip install matplotlib numpy`)

## File Structure

```
├── Makefile               # Build configuration
├── README.md              # This file
├── main.cu                # Benchmark driver
├── serial_matmul.h        # CPU baseline
├── naive_matmul.cu        # Naive GPU kernel
├── tiled_matmul.cu        # Tiled GPU kernel (shared memory)
└── generate_figures.py    # Python script to create all 5 report figures
```

## Requirements

- NVIDIA GPU (any CUDA-capable GPU)
- CUDA Toolkit (nvcc compiler)
- g++ with C++17 support
- Linux or WSL recommended

## Common Issues

| Problem | Solution |
|---------|----------|
| `nvcc: command not found` | Install CUDA Toolkit or add it to PATH |
| `no kernel image is available` | Change `ARCH` in Makefile to match your GPU |
| First run seems slow | Normal — GPU context initialization. Second run onward is accurate. |
| Correctness check fails | Check that epsilon (1e-4) is appropriate for your accumulation order |
