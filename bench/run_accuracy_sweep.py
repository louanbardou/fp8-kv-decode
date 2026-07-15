"""Runs the needle-in-a-haystack sweep against a real vLLM engine, comparing
KV-cache dtypes (baseline bf16/auto vs fp8) across context lengths and needle
depths.

This does NOT run locally -- it needs a GPU and a real vLLM install, neither
of which I have on my laptop. Writing and reviewing it here, actual execution
happens on the HPC cluster once it's synced over. Grounded against the vLLM
fork's actual current API (vllm/entrypoints/llm.py, vllm/config/cache.py) as
of the commit this was written against, not from memory -- vLLM's engine args
have changed shape across versions before.

Usage (on the cluster, inside the vLLM fork's env):
    python bench/run_accuracy_sweep.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --kv-cache-dtypes auto fp8 \
        --context-lengths 4096 16384 65536 131072 \
        --depths 0.0 0.25 0.5 0.75 1.0 \
        --trials-per-cell 5 \
        --output bench/results/accuracy_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.needle_haystack import build_prompt, score


def _git_commit(repo_path: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "no-gpu-detected"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--kv-cache-dtypes",
        nargs="+",
        default=["auto", "fp8"],
        help="one full LLM load per dtype -- kv_cache_dtype is a load-time arg",
    )
    p.add_argument("--context-lengths", nargs="+", type=int, required=True)
    p.add_argument("--depths", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--trials-per-cell", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument(
        "--attention-backend",
        default=None,
        help=(
            "force a specific backend via AttentionConfig.backend, e.g. TRITON_ATTN "
            "or FLASH_ATTN. Left as None (auto) vLLM will likely pick FA3 on Hopper, "
            "which is not what we want to test here."
        ),
    )
    p.add_argument("--output", type=Path, default=Path("bench/results/accuracy_sweep.csv"))
    p.add_argument(
        "--max-model-len-buffer",
        type=int,
        default=1024,
        help="extra tokens over the largest context length, for the question + answer",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # imports live here, not at module top: this file has to be importable
    # (and its logic unit-testable) on a machine without vllm/torch installed.
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    max_context = max(args.context_lengths)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.output.exists()

    vllm_repo = Path(__file__).resolve().parent.parent.parent / "forks" / "vllm"
    vllm_commit = _git_commit(vllm_repo)
    gpu = _gpu_name()

    with args.output.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "timestamp_utc", "model", "gpu", "vllm_commit", "attention_backend",
                    "kv_cache_dtype", "context_length", "depth", "trial",
                    "correct", "latency_s",
                ]
            )

        llm_kwargs = dict(
            max_model_len=max_context + args.max_model_len_buffer,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
        )
        if args.attention_backend:
            llm_kwargs["attention_config"] = {"backend": args.attention_backend}

        for kv_dtype in args.kv_cache_dtypes:
            print(f"[{kv_dtype}] loading model (this is the slow part)...")
            llm = LLM(
                model=args.model,
                kv_cache_dtype=kv_dtype,
                **llm_kwargs,
            )

            for context_length in args.context_lengths:
                for depth in args.depths:
                    for trial in range(args.trials_per_cell):
                        rng = random.Random(
                            (args.seed, context_length, depth, trial).__hash__()
                        )
                        prompt, needle = build_prompt(
                            context_tokens=context_length,
                            depth_pct=depth,
                            rng=rng,
                            count_tokens=count_tokens,
                        )

                        t0 = time.perf_counter()
                        output = llm.generate([prompt], sampling_params, use_tqdm=False)
                        latency_s = time.perf_counter() - t0

                        response = output[0].outputs[0].text
                        correct = score(response, needle)

                        writer.writerow(
                            [
                                datetime.now(timezone.utc).isoformat(),
                                args.model, gpu, vllm_commit, args.attention_backend or "auto",
                                kv_dtype, context_length, depth, trial,
                                int(correct), f"{latency_s:.3f}",
                            ]
                        )
                        f.flush()
                        print(
                            f"  {kv_dtype} ctx={context_length} depth={depth} "
                            f"trial={trial} correct={correct} ({latency_s:.2f}s)"
                        )

            del llm  # free GPU memory before loading the next kv_cache_dtype

    print(f"done, {args.output}")


if __name__ == "__main__":
    main()
