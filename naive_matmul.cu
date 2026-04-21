// naive_matmul.cu
// Naive CUDA matrix multiplication kernel
// One thread per output element, all reads from global memory.
//
// ─────────────────────────────────────────────────────────────
// Analogy: Imagine 1,000 cashiers at a grocery store. Each one
// handles a different customer (output element), which is great —
// no waiting in line! But every single cashier has to walk to the
// stockroom in the basement for EVERY item they need to scan.
// The stockroom (global memory) has a narrow doorway, and with
// 1,000 cashiers all trying to squeeze through, it becomes the
// new bottleneck. The math is fast; the memory trips are slow.
// ─────────────────────────────────────────────────────────────

#ifndef NAIVE_MATMUL_CU
#define NAIVE_MATMUL_CU

#include <cuda_runtime.h>
#include <stdio.h>

// ─────────────────────────────────────────────────────────────
// CUDA error checking macro
// Always check CUDA calls — silent failures are the worst kind.
// ─────────────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = call;                                       \
        if (err != cudaSuccess) {                                     \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",             \
                    __FILE__, __LINE__, cudaGetErrorString(err));     \
            exit(EXIT_FAILURE);                                       \
        }                                                             \
    } while (0)

// ─────────────────────────────────────────────────────────────
// Naive kernel: each thread computes one element of C
//
// Thread (row, col) computes:
//   C[row][col] = Σ(k=0..K-1) A[row][k] * B[k][col]
//
// Every A[row][k] and B[k][col] is loaded from GLOBAL memory
// (the GPU's DRAM, ~400-600 cycle latency). For an N×N matrix,
// each element of A is read N times across all threads in that
// row, and each element of B is read N times across all threads
// in that column. Total global reads: 2 × N³. Ouch.
// ─────────────────────────────────────────────────────────────
__global__ void naive_matmul_kernel(const float* A, const float* B, float* C,
                                     int M, int N, int K) {
    // Map this thread to an output element
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // Which row of C
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // Which column of C

    // Bounds check — needed when N isn't a multiple of block size
    if (row < M && col < N) {
        float sum = 0.0f;

        // Walk across row of A and column of B
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
            // ↑ Both reads go to global memory every single time.
            // No data reuse. This is why we need tiling.
        }

        C[row * N + col] = sum;
    }
}

// ─────────────────────────────────────────────────────────────
// Launch wrapper — handles grid/block configuration and timing
//
// Block size: 16×16 = 256 threads per block
// Grid size:  ceil(N/16) × ceil(N/16) blocks
//
// For N=1024: grid is 64×64 = 4096 blocks = 1,048,576 threads
// Each thread does 1024 multiply-adds = ~2 billion FLOPs total
// ─────────────────────────────────────────────────────────────
float launch_naive_matmul(const float* d_A, const float* d_B, float* d_C,
                           int M, int N, int K) {
    // Thread block dimensions
    const int BLOCK_SIZE = 16;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);  // 16×16 = 256 threads

    // Grid dimensions — ceil division to cover entire matrix
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (M + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Create CUDA events for precise GPU timing
    // (std::chrono measures CPU time, not GPU time — useless for kernels)
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Record start, launch kernel, record stop
    CUDA_CHECK(cudaEventRecord(start));
    naive_matmul_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));

    // Wait for kernel to finish and compute elapsed time
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // Clean up events
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return ms;
}

#endif // NAIVE_MATMUL_CU
