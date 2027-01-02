#pragma once
// Per-architecture launch configuration for Hopper/Blackwell (sm_90+/sm_120, e.g., H100: 132 SMs, 50 MiB L2).
#define OKTIN_ARCH_HAS_CP_ASYNC 1
#define OKTIN_ARCH_MIN_BLOCKS_MMA 2
#define OKTIN_ARCH_PREFILL_TILE_M 128
#define OKTIN_ARCH_PREFILL_TILE_N 128
#define OKTIN_ARCH_PREFILL_STAGES 4
#define OKTIN_ARCH_PREFILL_WARPS 8
#define OKTIN_ARCH_WAVE_ALIGN_BLOCKS 132
#define OKTIN_ARCH_L2_PERSIST_BYTES 37748736
#define OKTIN_ARCH_MAX_KERNEL_STACK_BYTES 64

// Blackwell NVFP4 (E2M1 + E4M3 microscaling, P-094) readiness guard (PLAN-012 T5).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define OKTIN_ARCH_HAS_NVFP4 1
#else
#define OKTIN_ARCH_HAS_NVFP4 0
#endif
