"""Capture the unfiltered vLLM Qwen4Exp vocabulary and layer boundaries offline."""
import argparse
import json
import os
from pathlib import Path

import torch


def attach(model):
    lm = getattr(model, "language_model", model)
    if getattr(lm, "screened_head", None) is not None:
        raise ValueError("disable the screened head for raw vocabulary comparisons")
    rows = model.teacher_rows = {}

    def record(key, value):
        rows.setdefault(key, []).append(value.detach()[-1].clone())

    def attention(module, args, kwargs, output):
        record("attn_in", kwargs["hidden_states"])
        record("attn_out", output)

    def mlp(module, args, output):
        record("mlp_in", args[0])
        record("mlp_out", output)

    def head(module, args, output):
        record("head", args[1])
        record("logits", output)

    for layer in lm.model.layers:
        attn = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
        attn.register_forward_hook(attention, with_kwargs=True)
        layer.mlp.register_forward_hook(mlp)
    lm.logits_processor.register_forward_hook(head)
    return len(lm.model.layers)


def collect(model):
    rows = model.teacher_rows
    data = {k: torch.stack(v).cpu() for k, v in rows.items()}
    rows.clear()
    return data


def capture(engine, prompts, directory, steps):
    from vllm import SamplingParams

    layers, = engine.apply_model(attach)
    params = SamplingParams(temperature=0., max_tokens=steps, ignore_eos=True,
                            detokenize=False, repetition_penalty=1.)
    directory.mkdir(exist_ok=True)
    for name, ids in prompts.items():
        result, = engine.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        if result.prompt_token_ids != ids:
            raise ValueError(f"{name} prompt changed")
        tokens = list(result.outputs[0].token_ids)
        data, = engine.apply_model(collect)
        print(name, len(tokens), {k: tuple(v.shape) for k, v in data.items()}, flush=True)
        # Each non-final prefill chunk can have a discarded sampling row. A
        # single sequence, eager execution and no speculation make the final
        # steps contiguous. Check every retained argmax against the sampler.
        for key, value in data.items():
            n = 1 if key in ("logits", "head") else layers
            data[key] = value[-steps*n:].reshape(steps, n, value.size(-1)).squeeze(1).clone()
        if (len(tokens) != steps or data["logits"].argmax(-1).tolist() != tokens
                or not torch.isfinite(data["logits"]).all()):
            raise ValueError(f"{name} raw logits are masked or shifted")
        torch.save(dict(data, tokens=tokens, prompt=ids), directory / f"{name}.pt")
        print("SAVED", name, flush=True)


def main():
    from vllm import LLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text())
    if set(prompts) != {"paint", "deps", "log", "limit"} or args.steps <= 0:
        parser.error("expected the four benchmark prompts and a positive number of steps")
    root = os.environ["CK"]
    llm = LLM(model=root, tokenizer=root + "/tokenizer-compat", language_model_only=True,
              engram_config={"cpu_offload": False}, dtype="bfloat16", max_num_seqs=1,
              max_model_len=262144, max_num_batched_tokens=8192, enable_prefix_caching=True,
              gpu_memory_utilization=0.23, kv_cache_memory_bytes=10737418240,
              kv_cache_dtype="fp8_e4m3", mamba_cache_dtype="bfloat16",
              mamba_ssm_cache_dtype="bfloat16", async_scheduling=False,
              enforce_eager=True, enable_flashinfer_autotune=False, generation_config="vllm")
    capture(llm, prompts, args.output, args.steps)


if __name__ == "__main__":
    main()
