r"""Compare Gated DeltaNet prefill and decode against an FP32 reference.

nvcc -O3 -std=c++17 --use_fast_math -arch=sm_110 -Xcompiler -fPIC --shared \
    kernels/qwen4_gdn.cu -o libnvfp4.so
python3 tests/qwen4_gdn.py [--lib ./libnvfp4.so]
"""

import argparse
import ctypes

import torch


def reference(qkv, decay, beta, state, hk):
    hv, dv, dk = state.shape
    q, k, v = qkv.float().split([hk * dk, hk * dk, hv * dv], dim=1)

    def normalize(x):
        x = x.reshape(-1, hk, dk).repeat_interleave(hv // hk, dim=1)
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    q, k = normalize(q) / dk**0.5, normalize(k)
    out = []
    for t, value in enumerate(v.reshape(-1, hv, dv)):
        state = state * decay[t, :, None, None]
        delta = (value - (state @ k[t, :, :, None]).squeeze(-1)) * beta[t, :, None]
        state += delta.unsqueeze(-1) * k[t, :, None, :]
        out.append((state @ q[t, :, :, None]).squeeze(-1))
    return torch.stack(out), state


def run(gdn, qkv, decay, beta, initial, hk, chunk):
    stream = torch.cuda.current_stream().cuda_stream
    hv, dv, dk = initial.shape
    state = initial.clone()
    out = qkv.new_full((len(qkv), hv, dv), torch.nan)
    for t in range(0, len(qkv), chunk):
        rc = gdn(qkv[t].data_ptr(), decay[t].data_ptr(), beta[t].data_ptr(),
                 state.data_ptr(), out[t].data_ptr(), min(chunk, len(qkv) - t),
                 hk, hv, dk, dv, stream)
        if rc:
            raise RuntimeError(f"oktin_qwen4_gdn returned CUDA error {rc}")
    return out, state


def check(gdn, tokens, hk, hv, dk, dv):
    qkv = torch.randn(tokens, 2 * hk * dk + hv * dv, device="cuda").bfloat16()
    decay = torch.exp(-0.2 * torch.rand(tokens, hv, device="cuda"))
    beta = torch.randn(tokens, hv, device="cuda").sigmoid()
    initial = torch.randn(hv, dv, dk, device="cuda") * 0.1
    # Make the normalization epsilon observable, and include reset and no-write gates.
    qkv[1, :2 * hk * dk] *= 1e-4
    qkv[2, :hk * dk] = 0
    decay[2, 0] = 0
    beta[2, -1] = 0
    args = (gdn, qkv, decay, beta, initial, hk)
    out, state = run(*args, chunk=tokens)
    steps, last = run(*args, chunk=1)
    ref_out, ref_state = reference(qkv, decay, beta, initial, hk)
    print(f"T={tokens} HK={hk} HV={hv} DK={dk} DV={dv} "
          f"out_max_abs={(out.float() - ref_out).abs().max().item():.6g} "
          f"state_max_abs={(state - ref_state).abs().max().item():.6g}")
    torch.testing.assert_close(out, steps, rtol=0, atol=0)
    torch.testing.assert_close(state, last, rtol=0, atol=0)
    # Compare directly with FP32, allowing half an ULP of BF16 rounding.
    torch.testing.assert_close(out.float(), ref_out, rtol=0.004, atol=5e-7)
    torch.testing.assert_close(state, ref_state, rtol=3e-5, atol=2e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", default="./libnvfp4.so")
    gdn = ctypes.CDLL(parser.parse_args().lib).oktin_qwen4_gdn
    gdn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    gdn.restype = ctypes.c_int
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        check(gdn, 37, 16, 32, 128, 128)
        check(gdn, 5, 3, 3, 64, 48)
        check(gdn, 9, 2, 6, 256, 16)


if __name__ == "__main__":
    main()
