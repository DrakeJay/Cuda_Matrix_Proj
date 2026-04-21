// tiled_matmul.cu
// Tiled CUDA matrix multiplication using shared memory
//
// ─────────────────────────────────────────────────────────────
// Analogy: Instead of 1,000 cashiers each walking to the basement
// stockroom for every item, we organize them into departments of
// 256 (16×16). Each department has a nearby cart (shared memory).
// One person per department fetches a batch of 16 items from the
// stockroom, loads them onto the cart, and everyone in the
// department reads from the cart at full speed. Only when the
// batch is used up does someone make the next stockroom trip.
//
// Result: stockroom trips drop by 16×. Everyone works faster
// because they're reading from a cart 5 feet away instead of
// a stockroom 10 floors down.
// ─────────────────────────────────────────────────────────────

#ifndef TILED_MATMUL_CU
#define TILED_MATMUL_CU

#include <cuda_runtime.h>
#include <stdio.h>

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
// Tiled kernel — the workhorse
//
// KEY IDEA: Instead of each thread reading an entire row/column
// from global memory (N reads), threads cooperatively load small
// T×T tiles into __shared__ memory, compute partial products,
// then advance to the next tile. Each element loaded into shared
// memory is reused T times by different threads in the block.
//
// Memory savings: global reads drop from O(N³) to O(N³/T)
// For T=16: that's a 16× reduction in memory traffic!
//
// TEMPLATE: We template on TILE_SIZE so the compiler can unroll
// loops and optimize register usage for each tile size.
// ─────────────────────────────────────────────────────────────
template <int TILE_SIZE>
__global__ void tiled_matmul_kernel(const float* A, const float* B, float* C,
                                     int M, int N, int K) {
    // ─── Shared memory tiles ───
    // These live in fast on-chip SRAM (~5 cycle latency)
    // vs. global memory DRAM (~400-600 cycle latency)
    // That's roughly 80-120× faster!
    //
    // Memory per block: 2 × TILE_SIZE² × 4 bytes
    //   T=8:   2 × 64  × 4 =   512 B
    //   T=16:  2 × 256 × 4 = 2,048 B  (2 KB)  ← sweet spot
    //   T=32:  2 × 1024× 4 = 8,192 B  (8 KB)
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    // Which output element does this thread compute?
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    // Accumulator for the dot product (lives in a register — fastest!)
    float sum = 0.0f;

    // ─── Slide tiles across the K dimension ───
    // We process the dot product in chunks of TILE_SIZE.
    // Each iteration = one "phase" of the tiled algorithm.
    //
    // Analogy: Reading a book one chapter at a time. Each chapter
    // (tile) is photocopied onto the department whiteboard. Everyone
    // reads the chapter, discusses it, then the next chapter is loaded.
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {

        // ─── PHASE 1: Cooperative tile load ───
        // Each thread loads ONE element of tile_A and ONE of tile_B.
        // Together, the 256 threads in a 16×16 block load the entire
        // 16×16 tile in a single coordinated step.
        //
        // BOUNDARY CHECK: If this thread's global index is out of
        // bounds, load 0.0 instead. This handles matrices whose
        // dimensions aren't multiples of TILE_SIZE.
        //
        // ⚠️ WRONG TURN WE HIT: Forgetting this boundary check
        // caused garbage values in the last tile for non-power-of-2
        // matrix sizes. Always check bounds!
        int a_col = t * TILE_SIZE + threadIdx.x;
        int b_row = t * TILE_SIZE + threadIdx.y;

        if (row < M && a_col < K)
            tile_A[threadIdx.y][threadIdx.x] = A[row * K + a_col];
        else
            tile_A[threadIdx.y][threadIdx.x] = 0.0f;

        if (b_row < K && col < N)
            tile_B[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        else
            tile_B[threadIdx.y][threadIdx.x] = 0.0f;

        // ─── BARRIER 1: Wait for ALL threads to finish loading ───
        // Without this, some threads might start reading tile data
        // before other threads have finished writing it!
        //
        // ⚠️ WRONG TURN WE HIT: We originally forgot this barrier.
        // The result? Most output elements were correct, but a random
        // subset were wrong. It took hours to track down because the
        // bug is a race condition — it depends on thread scheduling,
        // so it might not reproduce every run.
        __syncthreads();

        // ─── PHASE 2: Compute partial dot products ───
        // Each thread multiplies TILE_SIZE pairs from the shared tiles.
        // All reads are from shared memory (5 cycles) not global (400+)!
        //
        // For T=16, that's 16 multiply-adds using data that was
        // loaded ONCE from global memory but read by 16 different threads.
        // Data reuse = TILE_SIZE. This is the whole point.
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
        }

        // ─── BARRIER 2: Wait for ALL threads to finish computing ───
        // Before loading the NEXT tile, make sure nobody is still
        // reading from the CURRENT tile. Otherwise a fast thread
        // overwrites shared memory while a slow thread is still using it.
        //
        // ⚠️ WRONG TURN WE HIT: This was our most painful bug.
        // We had Barrier 1 but forgot Barrier 2. The kernel passed
        // correctness tests 90% of the time and failed randomly.
        // Intermittent bugs are the hardest to find.
        __syncthreads();
    }

    // ─── Write final result to global memory ───
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ─────────────────────────────────────────────────────────────
// Launch wrapper — templated on tile size for easy comparison
//
// Usage:
//   float ms16 = launch_tiled_matmul<16>(d_A, d_B, d_C, N, N, N);
//   float ms32 = launch_tiled_matmul<32>(d_A, d_B, d_C, N, N, N);
// ─────────────────────────────────────────────────────────────
template <int TILE_SIZE>
float launch_tiled_matmul(const float* d_A, const float* d_B, float* d_C,
                           int M, int N, int K) {
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE,
              (M + TILE_SIZE - 1) / TILE_SIZE);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    tiled_matmul_kernel<TILE_SIZE><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return ms;
}

#endif // TILED_MATMUL_CU
