"""Configure per-process prefill arithmetic once, before graph capture."""

import os


def enabled(flag):
    mode = os.getenv(flag, "0")
    if mode not in ("0", "1"):
        raise ValueError(f"{flag} must be 0 or 1")
    return mode == "1"


def configure_reductions(cuda, mode):
    if mode == "0":
        return
    if mode != "1":
        raise ValueError("OKTIN_Q4_STRICT_GEMM must be 0 or 1")
    # torch 2.14 exposes both controls. A bool alone still allows split-K.
    # This removes the observed HC batch-shape dependency on Thor. It does
    # not guarantee identical cuBLAS kernels on other devices or versions.
    cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    cuda.preferred_blas_library("cublaslt")
