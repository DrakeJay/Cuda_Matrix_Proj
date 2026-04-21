# ─────────────────────────────────────────────────────────────
# Makefile for CUDA Matrix Multiplication Benchmark
#
# Usage:
#   make            Build the benchmark binary
#   make run        Build and run
#   make clean      Remove build artifacts
#   make profile    Run with nvprof (if available)
#
# Requirements:
#   - NVIDIA GPU with CUDA support
#   - nvcc (CUDA compiler) installed
#   - g++ for host code compilation
#
# Adjust ARCH to match your GPU's compute capability:
#   Tesla K80:       sm_37  ← (your GPU)
#   GTX 1080:        sm_61
#   RTX 2080:        sm_75
#   RTX 3080/3090:   sm_86
#   RTX 4090:        sm_89
#   A100:            sm_80
#   H100:            sm_90
# ─────────────────────────────────────────────────────────────

# ── Configuration ──
NVCC       = nvcc
ARCH       = sm_37          # Tesla K80 = compute capability 3.7
NVCC_FLAGS = -O2 -arch=$(ARCH) -std=c++17
TARGET     = matmul_bench

# ── Source files ──
SOURCES    = main.cu
HEADERS    = serial_matmul.h naive_matmul.cu tiled_matmul.cu

# ── Build rules ──

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET) $(SOURCES)
	@echo ""
	@echo "╔══════════════════════════════════════════════════╗"
	@echo "║  Build successful!                              ║"
	@echo "║  Run with: ./matmul_bench                       ║"
	@echo "╚══════════════════════════════════════════════════╝"

run: $(TARGET)
	./$(TARGET)

# Profile with nvprof (deprecated) or Nsight Compute
profile: $(TARGET)
	@if command -v ncu > /dev/null 2>&1; then \
		echo "Running with Nsight Compute..."; \
		ncu --set full -o matmul_profile ./$(TARGET); \
	elif command -v nvprof > /dev/null 2>&1; then \
		echo "Running with nvprof..."; \
		nvprof --print-gpu-trace ./$(TARGET); \
	else \
		echo "No profiler found. Install Nsight Compute or nvprof."; \
	fi

clean:
	rm -f $(TARGET) *.o *.ncu-rep

.PHONY: all run profile clean
