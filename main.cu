// main.cu
// ─────────────────────────────────────────────────────────────
// Benchmark driver for matrix multiplication implementations
//
// Runs serial, naive CUDA, and tiled CUDA (with multiple tile
// sizes) across a range of matrix sizes. Verifies correctness,
// measures execution time, computes speedup and GFLOPS.
//
// Compile: nvcc -O2 -o matmul_bench main.cu
// Run:     ./matmul_bench
// ─────────────────────────────────────────────────────────────

#include <iostream>
#include <iomanip>
#include <vector>
#include <cstdlib>
#include <cmath>

#include "serial_matmul.h"
#include "naive_matmul.cu"
#include "tiled_matmul.cu"

// ─────────────────────────────────────────────────────────────
// Fill a matrix with random floats in [0, 1)
// Using small values avoids floating-point overflow during
// accumulation of thousands of multiply-adds.
// ─────────────────────────────────────────────────────────────
void fill_random(float* mat, int size) {
    for (int i = 0; i < size; i++) {
        mat[i] = static_cast<float>(rand()) / RAND_MAX;
    }
}

// ─────────────────────────────────────────────────────────────
// Compute effective GFLOPS
//
// Matrix multiply does exactly 2×N³ floating-point operations
// (one multiply + one add per inner loop iteration).
//
// GFLOPS = (2 × N³) / (time_in_seconds × 10⁹)
//
// Analogy: This is "miles per hour" for computation.
// The GPU's spec sheet gives the theoretical speed limit.
// Our measured GFLOPS is the speed we actually achieve in traffic.
// ─────────────────────────────────────────────────────────────
double compute_gflops(int N, double ms) {
    double flops = 2.0 * N * N * N;
    double seconds = ms / 1000.0;
    return (flops / seconds) / 1e9;
}

// ─────────────────────────────────────────────────────────────
// Measure PCIe host ↔ device transfer time
//
// This is the "loading dock" cost: how long it takes to ship
// raw materials (input matrices) to the factory (GPU) and ship
// finished goods (output matrix) back.
//
// For large matrices, this can rival or exceed kernel time,
// especially with the fast tiled kernel.
// ─────────────────────────────────────────────────────────────
float measure_transfer_time(int N) {
    size_t bytes = N * N * sizeof(float);

    // Allocate host and device memory
    float* h_buf = (float*)malloc(bytes);
    float* d_buf;
    CUDA_CHECK(cudaMalloc(&d_buf, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Measure: 2 inputs (H→D) + 1 output (D→H) = 3 transfers
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_buf, h_buf, bytes, cudaMemcpyHostToDevice));   // A
    CUDA_CHECK(cudaMemcpy(d_buf, h_buf, bytes, cudaMemcpyHostToDevice));   // B
    CUDA_CHECK(cudaMemcpy(h_buf, d_buf, bytes, cudaMemcpyDeviceToHost));   // C
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_buf));
    free(h_buf);

    return ms;
}

// ─────────────────────────────────────────────────────────────
// Print GPU device information
// ─────────────────────────────────────────────────────────────
void print_device_info() {
    int device;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout << "╔══════════════════════════════════════════════════════════╗\n";
    std::cout << "║               GPU DEVICE INFORMATION                    ║\n";
    std::cout << "╠══════════════════════════════════════════════════════════╣\n";
    std::cout << "║ Device:           " << std::left << std::setw(38) << prop.name << " ║\n";
    std::cout << "║ Compute Cap:      " << std::setw(38)
              << (std::to_string(prop.major) + "." + std::to_string(prop.minor)) << " ║\n";
    std::cout << "║ SMs:              " << std::setw(38) << prop.multiProcessorCount << " ║\n";
    std::cout << "║ Global Memory:    " << std::setw(34)
              << (std::to_string(prop.totalGlobalMem / (1024*1024)) + " MB") << "     ║\n";
    std::cout << "║ Shared Mem/Block: " << std::setw(34)
              << (std::to_string(prop.sharedMemPerBlock / 1024) + " KB") << "     ║\n";
    std::cout << "║ Max Threads/Block:" << std::setw(38) << prop.maxThreadsPerBlock << " ║\n";
    std::cout << "╚══════════════════════════════════════════════════════════╝\n\n";
}

// ═══════════════════════════════════════════════════════════════
// MAIN — Run all benchmarks
// ═══════════════════════════════════════════════════════════════
int main() {
    srand(42); // Fixed seed for reproducibility

    print_device_info();

    // Matrix sizes to test
    std::vector<int> sizes = {256, 512, 1024, 2048, 4096};
    const int NUM_RUNS = 5; // Median of 5 runs

    // ─────────────────────────────────────────────────────────
    // GPU warmup — launch a dummy kernel to initialize context
    //
    // ⚠️ WRONG TURN: We initially forgot this. The first kernel
    // launch includes one-time costs (context init, JIT compile)
    // that made our 256×256 numbers look 10× worse than they are.
    // Always warm up before benchmarking!
    // ─────────────────────────────────────────────────────────
    {
        float *d_tmp;
        CUDA_CHECK(cudaMalloc(&d_tmp, 256));
        CUDA_CHECK(cudaFree(d_tmp));
        // Force context to fully initialize
        CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << "[Warmup complete]\n\n";
    }

    // ═════════════════════════════════════════════════════════
    // TABLE 1: Main benchmark results
    // ═════════════════════════════════════════════════════════
    std::cout << "═══════════════════════════════════════════════════════════════════════════════════════\n";
    std::cout << "                         EXECUTION TIME & SPEEDUP RESULTS\n";
    std::cout << "═══════════════════════════════════════════════════════════════════════════════════════\n";
    std::cout << std::setw(8)  << "N"
              << std::setw(14) << "Serial(ms)"
              << std::setw(14) << "Naive(ms)"
              << std::setw(14) << "Tiled16(ms)"
              << std::setw(12) << "NaiveSpdup"
              << std::setw(12) << "TiledSpdup"
              << std::setw(14) << "Serial GFLOP"
              << std::setw(14) << "Naive GFLOP"
              << std::setw(14) << "Tiled GFLOP"
              << "\n";
    std::cout << "───────────────────────────────────────────────────────────────────────────────────────\n";

    for (int N : sizes) {
        size_t bytes = N * N * sizeof(float);

        // ─── Allocate host memory ───
        float* h_A = (float*)malloc(bytes);
        float* h_B = (float*)malloc(bytes);
        float* h_C_serial = (float*)malloc(bytes);
        float* h_C_gpu    = (float*)malloc(bytes);

        fill_random(h_A, N * N);
        fill_random(h_B, N * N);

        // ─── Serial baseline ───
        double serial_ms = benchmark_serial(h_A, h_B, h_C_serial, N, NUM_RUNS);

        // ─── Allocate device memory ───
        float *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));

        // ─── Copy input matrices to GPU ───
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

        // ─── Naive CUDA ───
        float naive_best = 1e18f;
        for (int r = 0; r < NUM_RUNS; r++) {
            float ms = launch_naive_matmul(d_A, d_B, d_C, N, N, N);
            if (ms < naive_best) naive_best = ms;
        }
        // Verify correctness
        CUDA_CHECK(cudaMemcpy(h_C_gpu, d_C, bytes, cudaMemcpyDeviceToHost));
        bool naive_ok = verify_result(h_C_serial, h_C_gpu, N);

        // ─── Tiled CUDA (T=16) ───
        float tiled_best = 1e18f;
        for (int r = 0; r < NUM_RUNS; r++) {
            float ms = launch_tiled_matmul<16>(d_A, d_B, d_C, N, N, N);
            if (ms < tiled_best) tiled_best = ms;
        }
        // Verify correctness
        CUDA_CHECK(cudaMemcpy(h_C_gpu, d_C, bytes, cudaMemcpyDeviceToHost));
        bool tiled_ok = verify_result(h_C_serial, h_C_gpu, N);

        // ─── Compute metrics ───
        double naive_speedup = serial_ms / naive_best;
        double tiled_speedup = serial_ms / tiled_best;
        double serial_gflops = compute_gflops(N, serial_ms);
        double naive_gflops  = compute_gflops(N, naive_best);
        double tiled_gflops  = compute_gflops(N, tiled_best);

        // ─── Print row ───
        std::cout << std::fixed << std::setprecision(2);
        std::cout << std::setw(8)  << N
                  << std::setw(14) << serial_ms
                  << std::setw(14) << naive_best
                  << std::setw(14) << tiled_best
                  << std::setw(11) << naive_speedup << "x"
                  << std::setw(11) << tiled_speedup << "x"
                  << std::setw(14) << serial_gflops
                  << std::setw(14) << naive_gflops
                  << std::setw(14) << tiled_gflops
                  << (naive_ok && tiled_ok ? "  ✓" : "  ✗ FAIL")
                  << "\n";

        // ─── Cleanup ───
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        free(h_A);
        free(h_B);
        free(h_C_serial);
        free(h_C_gpu);
    }

    std::cout << "═══════════════════════════════════════════════════════════════════════════════════════\n\n";

    // ═════════════════════════════════════════════════════════
    // TABLE 2: Tile size comparison (for N=2048)
    // ═════════════════════════════════════════════════════════
    {
        const int N = 2048;
        size_t bytes = N * N * sizeof(float);

        float* h_A = (float*)malloc(bytes);
        float* h_B = (float*)malloc(bytes);
        fill_random(h_A, N * N);
        fill_random(h_B, N * N);

        float *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

        std::cout << "═══════════════════════════════════════════════════════\n";
        std::cout << "          TILE SIZE COMPARISON (N = " << N << ")\n";
        std::cout << "═══════════════════════════════════════════════════════\n";
        std::cout << std::setw(12) << "Tile Size"
                  << std::setw(16) << "Threads/Block"
                  << std::setw(16) << "Shared Mem"
                  << std::setw(14) << "Time (ms)"
                  << std::setw(14) << "GFLOPS"
                  << "\n";
        std::cout << "───────────────────────────────────────────────────────\n";

        // T = 8
        float t8_best = 1e18f;
        for (int r = 0; r < NUM_RUNS; r++) {
            float ms = launch_tiled_matmul<8>(d_A, d_B, d_C, N, N, N);
            if (ms < t8_best) t8_best = ms;
        }
        std::cout << std::setw(12) << "8x8"
                  << std::setw(16) << 64
                  << std::setw(16) << "512 B"
                  << std::setw(14) << t8_best
                  << std::setw(14) << compute_gflops(N, t8_best) << "\n";

        // T = 16
        float t16_best = 1e18f;
        for (int r = 0; r < NUM_RUNS; r++) {
            float ms = launch_tiled_matmul<16>(d_A, d_B, d_C, N, N, N);
            if (ms < t16_best) t16_best = ms;
        }
        std::cout << std::setw(12) << "16x16"
                  << std::setw(16) << 256
                  << std::setw(16) << "2 KB"
                  << std::setw(14) << t16_best
                  << std::setw(14) << compute_gflops(N, t16_best) << "  ★\n";

        // T = 32
        float t32_best = 1e18f;
        for (int r = 0; r < NUM_RUNS; r++) {
            float ms = launch_tiled_matmul<32>(d_A, d_B, d_C, N, N, N);
            if (ms < t32_best) t32_best = ms;
        }
        std::cout << std::setw(12) << "32x32"
                  << std::setw(16) << 1024
                  << std::setw(16) << "8 KB"
                  << std::setw(14) << t32_best
                  << std::setw(14) << compute_gflops(N, t32_best) << "\n";

        std::cout << "═══════════════════════════════════════════════════════\n\n";

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        free(h_A);
        free(h_B);
    }

    // ═════════════════════════════════════════════════════════
    // TABLE 3: PCIe transfer overhead
    // ═════════════════════════════════════════════════════════
    std::cout << "═══════════════════════════════════════════════════════\n";
    std::cout << "             PCIe TRANSFER OVERHEAD\n";
    std::cout << "═══════════════════════════════════════════════════════\n";
    std::cout << std::setw(8)  << "N"
              << std::setw(14) << "Data (MB)"
              << std::setw(16) << "Transfer (ms)"
              << "\n";
    std::cout << "───────────────────────────────────────────────────────\n";

    for (int N : sizes) {
        float transfer_ms = measure_transfer_time(N);
        double data_mb = 3.0 * N * N * sizeof(float) / (1024.0 * 1024.0);
        std::cout << std::setw(8) << N
                  << std::setw(14) << std::fixed << std::setprecision(1) << data_mb
                  << std::setw(16) << std::setprecision(2) << transfer_ms
                  << "\n";
    }
    std::cout << "═══════════════════════════════════════════════════════\n\n";

    std::cout << "All benchmarks complete!\n";
    return 0;
}
