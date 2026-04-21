// serial_matmul.h
// Serial (CPU) matrix multiplication baseline
// Compiled with: g++ -O2
// This is the "one painter, one room at a time" approach.

#ifndef SERIAL_MATMUL_H
#define SERIAL_MATMUL_H

#include <vector>
#include <chrono>
#include <iostream>
#include <cmath>

// ─────────────────────────────────────────────────────────────
// Standard triple-loop matrix multiplication: C = A × B
// A is M×K, B is K×N, C is M×N (all stored row-major)
//
// Analogy: One student taking an exam alone — they answer every
// question one at a time, looking up every reference manually.
// Correct, but painfully slow for large exams.
// ─────────────────────────────────────────────────────────────
void serial_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                // Row i of A (horizontal sweep) × Column j of B (vertical sweep)
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Benchmarking wrapper — returns elapsed time in milliseconds
// ─────────────────────────────────────────────────────────────
double benchmark_serial(const float* A, const float* B, float* C, int N, int runs = 5) {
    double best = 1e18;
    for (int r = 0; r < runs; r++) {
        auto start = std::chrono::high_resolution_clock::now();
        serial_matmul(A, B, C, N, N, N);
        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        if (ms < best) best = ms;
    }
    return best;
}

// ─────────────────────────────────────────────────────────────
// Correctness verification — compare GPU output vs serial output
//
// Why 1e-4 and not exact equality?
// Floating-point math is NOT associative. The CPU may use 80-bit
// extended precision internally, while the GPU uses strict 32-bit.
// Accumulating thousands of multiply-adds in different orders
// produces slightly different rounding. 1e-4 relative tolerance
// catches real bugs without flagging harmless precision drift.
// ─────────────────────────────────────────────────────────────
bool verify_result(const float* ref, const float* test, int N, float epsilon = 1e-4f) {
    int errors = 0;
    for (int i = 0; i < N * N; i++) {
        float diff = std::fabs(ref[i] - test[i]);
        float denom = std::max(std::fabs(ref[i]), 1e-7f); // avoid division by zero
        if (diff / denom > epsilon) {
            if (errors < 5) { // Print first 5 mismatches
                std::cerr << "  MISMATCH at index " << i
                          << ": expected " << ref[i]
                          << ", got " << test[i]
                          << " (diff=" << diff << ")\n";
            }
            errors++;
        }
    }
    if (errors > 0) {
        std::cerr << "  Total mismatches: " << errors << " / " << N * N << "\n";
        return false;
    }
    return true;
}

#endif // SERIAL_MATMUL_H
