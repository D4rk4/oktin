#!/usr/bin/env bash
set -euo pipefail

# Checks ptxas stack frame and spill budgets across target CUDA architectures.
ARCHS="${OKTIN_CUDA_STACK_ARCHS:-sm_75 sm_80 sm_86 sm_89}"
MAX_STACK_BYTES="${OKTIN_CUDA_MAX_STACK_BYTES:-64}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

fail=0
for arch in $ARCHS; do
  for cu in crates/oktin-cuda/kernels/mini_blas_gemm.cu crates/oktin-cuda/kernels/oktin_kernels.cu; do
    out="$TMP_DIR/$(basename "$cu" .cu)_${arch}.o"
    log="$TMP_DIR/$(basename "$cu" .cu)_${arch}.log"
    nvcc -std=c++17 -O3 -arch="$arch" --ptxas-options=-v -c "$cu" -o "$out" >"$log" 2>&1
    if ! python3 - "$log" "$arch" "$cu" "$MAX_STACK_BYTES" <<'PY'
import re, sys
log_path, arch, cu, max_stack = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cur = "<unknown>"
bad = []
with open(log_path) as f:
    for line in f:
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            continue
        m2 = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m2:
            stack, sst, sld = map(int, m2.groups())
            if stack > max_stack or sst > 0 or sld > 0:
                bad.append((cur, stack, sst, sld))
if bad:
    print(f"FAIL {arch} {cu}:", file=sys.stderr)
    for cur, stack, sst, sld in bad:
        print(f"  {cur}: stack={stack}B spill_store={sst}B spill_load={sld}B", file=sys.stderr)
    sys.exit(1)
print(f"OK   {arch} {cu} (max_stack<={max_stack}B, spills=0)")
PY
    then
      fail=1
    fi
  done
done
exit "$fail"
