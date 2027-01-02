#pragma once
// Per-architecture launch configuration for Turing (sm_75, e.g., T4: 40 SMs, 4 MiB L2).
// No cp.async available; uses double-buffered SMEM and FP16 m16n8k8 MMA.
#define OKTIN_ARCH_HAS_CP_ASYNC 0
#define OKTIN_ARCH_MIN_BLOCKS_MMA 2
#define OKTIN_ARCH_PREFILL_TILE_M 64
#define OKTIN_ARCH_PREFILL_TILE_N 64
#define OKTIN_ARCH_PREFILL_STAGES 2
#define OKTIN_ARCH_PREFILL_WARPS 8
#define OKTIN_ARCH_WAVE_ALIGN_BLOCKS 40
#define OKTIN_ARCH_L2_PERSIST_BYTES 0
#define OKTIN_ARCH_MAX_KERNEL_STACK_BYTES 64
