#pragma once
// Per-architecture launch configuration for Ada Lovelace (sm_89, e.g., L4: 58 SMs / RTX 4090: 128 SMs, 48-72 MiB L2).
// Uses conservative min_blocks=2 to prevent local-memory register spills.
#define OKTIN_ARCH_HAS_CP_ASYNC 1
#define OKTIN_ARCH_MIN_BLOCKS_MMA 2
#define OKTIN_ARCH_PREFILL_TILE_M 64
#define OKTIN_ARCH_PREFILL_TILE_N 128
#define OKTIN_ARCH_PREFILL_STAGES 3
#define OKTIN_ARCH_PREFILL_WARPS 8
#define OKTIN_ARCH_WAVE_ALIGN_BLOCKS 58
#define OKTIN_ARCH_L2_PERSIST_BYTES 33554432
#define OKTIN_ARCH_MAX_KERNEL_STACK_BYTES 64
