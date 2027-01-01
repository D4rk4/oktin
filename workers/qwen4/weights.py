"""Direct loading of sharded ModelOpt Qwen4-MoE checkpoints for oktin-cuda."""
import ctypes as C
import json
import os
import re
import weakref
from contextlib import ExitStack
from types import SimpleNamespace

import torch
from safetensors import safe_open

from numerics import enabled


def _side_fp8(quant):
    """Follow Qwen4Exp's optional online conversion for ModelOpt mixed weights."""
    if not enabled("OKTIN_Q4_SIDE_FP8") or not quant:
        return False
    if (str(quant.get("quant_method")).lower() != "modelopt" or
            str(quant.get("quant_algo")).upper() != "MIXED_PRECISION"):
        return False
    # Do not convert an already-quantized target. A quantized draft or
    # routed expert has no bearing on the precision of the side matrices.
    side = re.compile(
        r"(?:^|\.)layers\.\d+\.(?:linear_attn\.(?:in_proj_qkvz?|in_proj_z|out_proj)"
        r"|self_attn\.(?:[qkvo]_proj|qkv_proj|indexer\.index_qk_proj)"
        r"|mlp\.shared_expert\.(?:gate_up|gate|up|down)_proj)(?:\.weight)?$"
    )
    return not any(side.search(k) and "mtp" not in k.split(".")
                   for k in (quant.get("quantized_layers") or {}))


def config(root, context):
    meta = json.loads((root / "config.json").read_text())
    text = meta.get("text_config", meta)
    if text["model_type"] not in ("qwen4_moe_text", "qwen4_moe", "qwen4_exp_text", "qwen4_exp"):
        raise ValueError("expected a Qwen4 MoE text config")
    c = SimpleNamespace(**text)
    c.output_gate_type = getattr(c, "output_gate_type", None) or c.hidden_act
    if not 1 <= context <= c.max_position_embeddings:
        raise ValueError("context outside checkpoint limits")
    if not 1 <= c.hc_count <= 16 or c.indexer_compress_ratio < 1 or c.indexer_budget < 1:
        raise ValueError("unsupported hyper-connection or index geometry")
    if len(c.layer_types) != c.num_hidden_layers or set(c.layer_types) - {
            "linear_attention", "full_attention", "indexed_attention", "qwen_sparse_attention"}:
        raise ValueError("unsupported attention layout")
    if (min(c.linear_num_value_heads, c.linear_num_key_heads, c.linear_value_head_dim,
            c.num_attention_heads, c.num_key_value_heads) <= 0 or
            c.linear_num_value_heads % c.linear_num_key_heads or
            c.linear_key_head_dim not in (64, 128, 256) or c.linear_value_head_dim % 16 or
            c.indexer_kv_heads != 1 or c.num_attention_heads % c.num_key_value_heads or
            c.indexer_budget % c.indexer_compress_ratio or
            c.hidden_act != "silu" or c.output_gate_type not in ("sigmoid", "silu")):
        raise ValueError("unsupported Qwen4 attention geometry")
    c.moe_layers = _moe_layers(c)
    if any(c.moe_layers):
        _check_experts(c)
    c.side_fp8 = _side_fp8(meta.get("quantization_config") or text.get("quantization_config"))
    c.fp8_kv = enabled("OKTIN_Q4_FP8_KV")
    c.context = context
    return c


def _gather_order():
    """PyTorch makes no public promise about the order of ties. Probe both CUDA paths."""
    for n, m in ((33, 513), (128, 32768)):
        ids = torch.arange(m, device="cuda")
        high = (ids % (m // 64)) == 3
        scores = high.float().expand(n, -1).clone()
        # A stable descending sort also passes an all-equal winner probe.
        # The gather path must leave this later, higher score in ID order.
        scores[1:, 3 + m // 64] = 2
        scores[0].fill_(-torch.inf)
        scores[0, :7] = 0
        expected = torch.cat((ids[high], ids[~high]))[:512].expand(n, -1).clone()
        expected[0] = ids[:512]
        if not torch.equal(scores.topk(512, sorted=False).indices, expected):
            return False
    return True


def _optional_kernel(api, flag, symbol, pointers):
    if not enabled(flag) or not api.bulk:
        return None
    fn = getattr(api, symbol, None)
    if fn is not None:
        fn.argtypes = [C.c_void_p] * pointers + [C.c_int, C.c_int, C.c_void_p]
        fn.restype = C.c_int
    return fn


def block_fp8_modes(thor):
    shared = enabled("OKTIN_Q4_FP8_SHARED")
    gdn = enabled("OKTIN_Q4_FP8_GDN_OUT")
    block = enabled("OKTIN_Q4_BLOCK_QKVZ")
    side = enabled("OKTIN_Q4_SIDE_FP8")
    if (shared or gdn or block or side) and not thor:
        raise ValueError("block FP8 projections require the Thor vLLM build")
    if side and (shared or gdn or block or enabled("OKTIN_Q4_FP8_QKVZ") or enabled("OKTIN_Q4_FP8_OUT")):
        raise ValueError("OKTIN_Q4_SIDE_FP8 conflicts with explicit FP8 projection overrides")
    if block and enabled("OKTIN_Q4_FP8_QKVZ"):
        raise ValueError("OKTIN_Q4_BLOCK_QKVZ conflicts with OKTIN_Q4_FP8_QKVZ")
    if gdn and enabled("OKTIN_Q4_FP8_OUT"):
        raise ValueError("OKTIN_Q4_FP8_GDN_OUT conflicts with OKTIN_Q4_FP8_OUT")
    return shared, gdn


def native(lib):
    api = C.CDLL(str(lib))
    ptr, integer = C.c_void_p, C.c_int
    api.oktin_q4_table.argtypes = [integer] * 3 + [ptr] * 3
    api.oktin_q4_table.restype = ptr
    api.oktin_q4_drop.argtypes = [ptr]
    api.oktin_q4_drop.restype = None
    api.oktin_q4_moe.argtypes = [ptr] * 6 + [integer, integer, ptr]
    api.oktin_q4_moe.restype = integer
    if hasattr(api, "oktin_q4_conv_silu"):
        api.oktin_q4_conv_silu.argtypes = [ptr] * 4 + [integer, integer, ptr]
    if hasattr(api, "oktin_q4_norm_gate"):
        api.oktin_q4_norm_gate.argtypes = [ptr] * 4 + [integer, integer, C.c_float, ptr]
    if hasattr(api, "oktin_q4_conv4"):
        api.oktin_q4_conv4.argtypes = [ptr] * 3 + [integer, ptr]
        api.oktin_q4_conv4.restype = integer
    api.oktin_q4_gdn.argtypes = [ptr] * 5 + [integer] * 5 + [ptr]
    api.oktin_q4_gdn.restype = integer
    if hasattr(api, "oktin_q4_gdn_replay"):
        api.oktin_q4_gdn_replay.argtypes = [ptr] * 5 + [integer] * 5 + [ptr] * 3
        api.oktin_q4_gdn_replay.restype = integer
    hc = [ptr] * 3 + [integer] * 3
    api.oktin_q4_hc_norm.argtypes = hc + [C.c_float, ptr]
    api.oktin_q4_hc_mix.argtypes = hc + [ptr]
    api.oktin_q4_gemv.argtypes = [ptr] * 3 + [integer, integer, ptr]
    api.oktin_q4_gemm.argtypes = [ptr] * 3 + [integer] * 3 + [ptr]
    api.oktin_q4_gemm.restype = integer
    if hasattr(api, "oktin_q4_gemm_packed"):
        api.oktin_q4_gemm_packed.argtypes = api.oktin_q4_gemm.argtypes
        api.oktin_q4_gemm_packed.restype = integer
    if hasattr(api, "oktin_q4_draft_scores"):
        api.oktin_q4_draft_scores.argtypes = [ptr] * 5 + [integer, integer, ptr]
        api.oktin_q4_draft_scores.restype = integer
    capability = torch.cuda.get_device_capability()
    api.thor = capability == (11, 0)
    api.fp8_shared, api.fp8_gdn_out = block_fp8_modes(api.thor)
    api.block_qkvz = enabled("OKTIN_Q4_BLOCK_QKVZ")
    api.fixed_hc = enabled("OKTIN_Q4_FIXED_HC") and api.thor
    api.moe_tail = enabled("OKTIN_Q4_MOE_TAIL") and api.thor
    api.split_router = enabled("OKTIN_Q4_SPLIT_ROUTER") and api.thor
    api.fp32_gates = enabled("OKTIN_Q4_FP32_GATES")
    api.split_gdn = enabled("OKTIN_Q4_SPLIT_GDN") and api.thor
    api.pad_hc = enabled("OKTIN_Q4_PAD_HC") and api.thor
    api.fp8_hc = enabled("OKTIN_Q4_FP8_HC")
    if api.fp8_hc and (not api.pad_hc or not api.fp32_gates or api.fixed_hc):
        raise ValueError("FP8 HC requires padded HC and FP32 gates on Thor without fixed panels")
    api.batched_pv = enabled("OKTIN_Q4_BATCHED_PV") and api.thor
    api.indexed_fp32_head = enabled("OKTIN_Q4_INDEXED_FP32_HEAD")
    # Other devices use project()'s BF16-input, FP32-output torch.mm path.
    if api.indexed_fp32_head and api.thor:
        if not hasattr(api, "oktin_q4_logits"):
            raise RuntimeError("indexed FP32 logits require the Thor vocabulary kernel")
        api.oktin_q4_logits.argtypes = api.oktin_q4_gemm.argtypes
        api.oktin_q4_logits.restype = integer
    if hasattr(api, "oktin_q4_screened"):
        api.oktin_q4_screened.argtypes = [ptr] * 4 + [integer] * 3 + [ptr]
        api.oktin_q4_screened.restype = integer
    large_chunks = int(os.getenv("OKTIN_PREFILL_CHUNK", "128")) >= 512
    api.bulk = api.thor and large_chunks
    api.hc_step = enabled("OKTIN_Q4_HC_STEP")
    if api.hc_step and not (api.bulk and api.fp8_hc):
        raise ValueError("OKTIN_Q4_HC_STEP requires bulk Thor prefill and FP8 HC")
    api.prefill_io = enabled("OKTIN_Q4_PREFILL_IO")
    if api.prefill_io and not (api.bulk and api.fp32_gates):
        raise ValueError("OKTIN_Q4_PREFILL_IO requires Thor bulk and FP32 gates")
    api.fast_index = enabled("OKTIN_Q4_FAST_INDEX") and api.bulk
    api.pack_qsa = enabled("OKTIN_Q4_PACK_QSA")
    # Grouped attention needs only Triton and BF16 KV. Leave the native
    # prefill and top-k paths under their independent capability checks.
    api.grouped_qsa = capability == (12, 1) and large_chunks and not enabled("OKTIN_Q4_FP8_KV")
    api.fast_qsa = enabled("OKTIN_Q4_FAST_QSA") and (api.bulk or api.grouped_qsa)
    api.short_qsa = enabled("OKTIN_Q4_SHORT_QSA") and api.fast_qsa
    api.verify_io = enabled("OKTIN_Q4_VERIFY_IO") and api.thor
    api.qk_prep = enabled("OKTIN_Q4_QK_PREP") and api.bulk
    api.prefill = api.bulk and hasattr(api, "oktin_q4_has_prefill") and api.oktin_q4_has_prefill()
    if api.prefill:
        api.oktin_q4_prefill.argtypes = api.oktin_q4_moe.argtypes
        api.oktin_q4_prefill.restype = integer
        if hasattr(api, "oktin_q4_prefill_bf16"):
            api.oktin_q4_prefill_bf16.argtypes = api.oktin_q4_moe.argtypes
            api.oktin_q4_prefill_bf16.restype = integer
    if hasattr(api, "oktin_q4_index"):
        api.oktin_q4_index.argtypes = [ptr] * 3 + [integer, integer, ptr]
        api.oktin_q4_index.restype = integer
    if hasattr(api, "oktin_q4_qsa"):
        api.oktin_q4_qsa.argtypes = [ptr] * 8 + [integer, integer, ptr]
        api.oktin_q4_qsa.restype = integer
    api.fused_qsa = _optional_kernel(api, "OKTIN_Q4_FUSED_QSA", "oktin_q4_qsa_fused", 6)
    api.verify_qsa = _optional_kernel(api, "OKTIN_Q4_VERIFY_QSA", "oktin_q4_qsa_fused", 6)
    api.fused_topk = _optional_kernel(api, "OKTIN_Q4_FUSED_TOPK", "oktin_q4_index_topk", 5)
    if (api.fused_topk is not None or api.fast_index) and not _gather_order():
        api.fused_topk = None
        api.fast_index = False
    api.paired_index = enabled("OKTIN_Q4_PAIRED_INDEX") and api.fast_index
    mode = os.getenv("OKTIN_CUDA_NVFP4_MOE", "w4a32")
    if mode not in ("w4a32", "w4a16", "w4a4"):
        raise ValueError("OKTIN_CUDA_NVFP4_MOE must be w4a32, w4a16 or w4a4")
    api.w4a4 = mode == "w4a4"
    api.cutlass_moe = api.w4a4 and capability in ((12, 0), (12, 1))
    if api.w4a4 and not (api.thor or api.cutlass_moe):
        raise RuntimeError("W4A4 requires Thor CuTe-DSL or FlashInfer CUTLASS on SM120/121")
    api.w4a4_runner = None
    api.tiled = mode == "w4a16"
    if api.tiled:
        if not (api.thor and hasattr(api, "oktin_q4_has_tcgen05") and api.oktin_q4_has_tcgen05()):
            raise RuntimeError("W4A16 requires Thor and OKTIN_CUDA_ARCH=sm_110a with CUDA 13.2+")
        api.oktin_q4_table_tcgen05.argtypes = api.oktin_q4_table.argtypes
        api.oktin_q4_table_tcgen05.restype = ptr
    return api


def attention_tiles(api, weight):
    """Keep row-major BF16 for prefill and cache coalesced tiles for short blocks."""
    rows, width = weight.shape
    if (api.thor and width == 2048 and 2048 <= rows < 65536 and rows % 16 == 0
            and hasattr(api, "oktin_q4_gemm_packed")):
        return weight.view(rows // 16, 16, width // 32, 32).transpose(1, 2).contiguous()
    return None


def project(api, x, weight, tiles=None, *, fp32=False):
    """Use Thor kernels for a single token and aligned short verification blocks."""
    rows, width = weight.shape
    hc = width == 8192 and rows in (256, 260)
    dense = width in (2048, 4096)
    tiled = hc or (dense and rows >= 2048 and rows % 16 == 0)
    if (not api.thor or x.ndim != 2 or x.size(1) != width or not 1 <= len(x) <= 8
            or not (tiled or (dense and len(x) == 1))
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not x.is_cuda or weight.device != x.device
            or not x.is_contiguous() or not weight.is_contiguous()
            or (x.data_ptr() | weight.data_ptr()) % 32):
        if fp32:
            if (x.ndim != 2 or x.size(1) != width or x.dtype != torch.bfloat16 or
                    weight.dtype != x.dtype or not x.is_cuda or weight.device != x.device):
                raise ValueError("unsupported indexed FP32 vocabulary projection")
            return torch.mm(x, weight.T, out_dtype=torch.float32)
        return torch.nn.functional.linear(x, weight)
    out = x.new_empty((len(x), rows), dtype=torch.float32 if fp32 else x.dtype)
    stream = torch.cuda.current_stream().cuda_stream
    ptrs = x.data_ptr(), weight.data_ptr(), out.data_ptr()
    # Keep the same reduction tree for an anchor alone or inside a verify block.
    if fp32:
        if tiles is not None or not dense or not tiled or rows < 65536:
            raise ValueError("invalid indexed FP32 vocabulary shape")
        rc = api.oktin_q4_logits(*ptrs, len(x), rows, width, stream)
    elif tiles is not None and tiled:
        # Dense attention can omit the final indexer projection. The leading
        # complete row tiles have the same layout in either case.
        if (tiles.shape[0] * 16 < rows or tiles.shape[1:] != (width // 32, 16, 32)
                or tiles.dtype != weight.dtype or tiles.device != weight.device or not tiles.is_contiguous()):
            raise ValueError("invalid BF16 attention tiles")
        rc = api.oktin_q4_gemm_packed(x.data_ptr(), tiles.data_ptr(), out.data_ptr(),
                                       len(x), rows, width, stream)
    elif not tiled:
        rc = api.oktin_q4_gemv(*ptrs, rows, width, stream)
    else:
        rc = api.oktin_q4_gemm(*ptrs, len(x), rows, width, stream)
    if rc:
        raise RuntimeError(f"CUDA BF16 projection failed ({rc})")
    return out


class Weights(ExitStack):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.shards = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}
        self.prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in self.shards else "model."

    def get(self, name):
        key = self.prefix + name if name != "lm_head.weight" else name
        shard = self.shards[key]
        if "/" in shard or not shard.endswith(".safetensors"):
            raise ValueError("expected a local safetensors shard")
        if shard not in self.files:
            self.files[shard] = self.enter_context(safe_open(self.path / shard, framework="pt", device="cpu"))
        return self.files[shard].get_tensor(key)

    def cuda(self, name):
        return self.get(name).cuda()

    def linear(self, prefix, *names):
        parts = [self.get(prefix + n + ".weight") for n in names]
        if any(t.dtype != torch.bfloat16 or t.ndim != 2 for t in parts):
            raise ValueError(f"expected BF16 projection at {prefix}{names}")
        return (torch.cat(parts) if len(parts) > 1 else parts[0]).cuda()


def _moe_layers(c):
    """Qwen4Exp numbers sparse steps from one and explicit dense indices from zero."""
    count = c.num_hidden_layers
    step = getattr(c, "decoder_sparse_step", 1)
    dense = getattr(c, "mlp_only_layers", None) or ()
    n = getattr(c, "num_experts", 0) or 0
    if (count < 1 or type(step) is not int or step < 1 or n < 0
            or any(type(i) is not int or not 0 <= i < count for i in dense)):
        raise ValueError("invalid Qwen4 MLP layer schedule")
    layers = tuple(n > 0 and i not in dense and (i + 1) % step == 0 for i in range(count))
    if not all(layers) and (getattr(c, "intermediate_size", 0) or 0) <= 0:
        raise ValueError("dense MLP layers require a positive intermediate_size")
    if (getattr(c, "shared_expert_intermediate_size", 0) or 0) < 0:
        raise ValueError("invalid shared expert width")
    return layers


def _check_experts(cfg):
    n, k = cfg.num_experts, cfg.num_experts_per_tok
    h, m = cfg.hidden_size, cfg.moe_intermediate_size
    if not (1 <= k <= min(n, 32) and 1 <= n <= 4096):
        raise ValueError("unsupported expert counts")
    if any(dim % 16 or not 16 <= dim <= 32768 for dim in (h, m)):
        raise ValueError("invalid NVFP4 dimensions")


def expert_mode(cfg, api):
    """Select the packed layout before reading weights. Only geometry can fall back."""
    _check_experts(cfg)
    h, m, k = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts_per_tok
    if api.w4a4:
        from w4a4 import supports_layout
        if supports_layout(h, m):
            return "w4a4"
    if api.tiled and (h, m, k) == (2048, 512, 8):
        return "w4a16"
    return "w4a32"


class Experts:
    """One packed table per layer. No BF16 expansion, even during cold load."""

    def __init__(self, weights, prefix, cfg, api):
        self.api = api
        n, h, m = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.h, self.m, self.k = h, m, cfg.num_experts_per_tok
        self.mode = expert_mode(cfg, api)
        tiled = self.mode == "w4a16"
        self.prefill = (api.prefill and self.mode == "w4a32" and (h, m, self.k) == (2048, 512, 8) and n <= 256)
        self.extra = 64 * h if tiled else 0
        self.w4a4 = None
        if self.mode == "w4a4":
            from w4a4 import W4A4
            self.w4a4 = W4A4(n, h, m, self.k, cutlass=getattr(api, "cutlass_moe", False))
        else:
            packed = torch.empty((n, 3, h * m // 2), dtype=torch.uint8)
            scales = torch.empty((n, 3, h * m // 16), dtype=torch.uint8)
            gains = torch.empty((n, 3), dtype=torch.float32)
        for i in range(n):
            for j, projection in enumerate(("gate", "up", "down")):
                name = f"{prefix}experts.{i}.{projection}_proj.weight"
                rows, cols = (h, m) if j == 2 else (m, h)
                w, s, g = (weights.get(name + ext) for ext in ("", "_scale", "_scale_2"))
                if (w.dtype != torch.uint8 or w.shape != (rows, cols // 2)
                        or s.dtype != torch.float8_e4m3fn or s.shape != (rows, cols // 16)
                        or g.dtype != torch.float32 or g.numel() != 1):
                    raise ValueError(f"invalid ModelOpt NVFP4 projection {name}")
                s = s.view(torch.uint8)
                if self.w4a4 is not None:
                    activation = weights.get(f"{prefix}experts.{i}.{projection}_proj.input_scale")
                    self.w4a4.load(i, j, w, s, g, activation)
                    continue
                if tiled:
                    # Write directly to the final packed CPU buffers, one matrix at a time.
                    shape = (rows // 64, cols // 16, 64)
                    packed[i, j].view(*shape, 8).copy_(w.view(rows // 64, 64, cols // 16, 8).transpose(1, 2))
                    scales[i, j].view(shape).copy_(s.view(rows // 64, 64, cols // 16).transpose(1, 2))
                else:
                    packed[i, j].copy_(w.flatten())
                    scales[i, j].copy_(s.flatten())
                gains[i, j] = g.reshape(())
        if self.w4a4 is not None:
            # The worker is single-stream. Share CuTe's graph resources and
            # pass each layer's packed weights explicitly on every call.
            geometry = (n, h, m, self.k)
            runner = api.w4a4_runner if getattr(api, "w4a4_geometry", None) == geometry else None
            self.w4a4.upload(runner)
            if runner is None:
                self.w4a4.warmup()
                api.w4a4_runner = self.w4a4.runner
                api.w4a4_geometry = geometry
            return
        self.weights = packed.cuda()
        self.scales = scales.cuda()
        upload = api.oktin_q4_table_tcgen05 if tiled else api.oktin_q4_table
        self.table = upload(h, m, n, self.weights.data_ptr(), self.scales.data_ptr(), gains.data_ptr())
        if not self.table:
            raise RuntimeError(f"failed to upload expert table {prefix}")
        weakref.finalize(self, api.oktin_q4_drop, self.table)

    def __call__(self, x, ids, probs):
        n, k = ids.shape
        if k != self.k or x.shape != (n, self.h) or probs.shape != ids.shape:
            raise ValueError("expert input shape mismatch")
        ids = ids.int().contiguous()
        probs = probs.float().contiguous()
        if self.w4a4 is not None:
            return self.w4a4(x, ids, probs)
        grouped = self.prefill and 512 <= n <= 4096
        extra = n * k * self.h if grouped else self.extra
        launch = self.api.oktin_q4_prefill if grouped else self.api.oktin_q4_moe
        if (grouped and x.dtype == torch.bfloat16 and x.is_contiguous()
                and x.data_ptr() % 16 == 0 and hasattr(self.api, "oktin_q4_prefill_bf16")):
            launch = self.api.oktin_q4_prefill_bf16
        else:
            x = x.float().contiguous()
        mid = x.new_empty(n * k * self.m + extra, dtype=torch.float32)
        out = torch.empty_like(x, dtype=torch.float32)
        rc = launch(self.table, x.data_ptr(), ids.data_ptr(), probs.data_ptr(),
                    mid.data_ptr(), out.data_ptr(), n, k, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA MoE launch failed ({rc})")
        return out.bfloat16()
