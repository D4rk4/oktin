#pragma once
// Selects per-architecture CUDA tile/launch-bound defaults based on __CUDA_ARCH__.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#include "config_sm120.cuh"
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#include "config_sm89.cuh"
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include "config_sm80.cuh"
#else
#include "config_sm75.cuh"
#endif
