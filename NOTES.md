2026-07-14 — starting this. Goal: reproduce the FP8 KV-cache accuracy regression vLLM's own blog post documents (91% -> 13% on needle-in-a-haystack at long context), then fix it with two-level FP32 accumulation and try to get it upstream. Forked vllm-project/vllm today. Reading the attention backends before writing anything.

Found the real target: vllm/v1/attention/ops/triton_unified_attention.py. The FlashAttention backend just calls out to the external flash-attn package for the actual FP8 matmul, so I can't fix anything there without patching a dependency I don't control. Triton backend is pure vLLM code and already has an fp32 accumulator, so the fix needs to change how/when it applies scales, not bolt on fp32 accumulation from scratch like I originally assumed.

Also: vLLM's root has an AGENTS.md that requires disclosing AI assistance in the PR description and forbids "pure code-agent PRs." Good to know before I write anything client-facing later.

No long-context accuracy test exists anywhere in the repo (checked for needle/niah/ruler, nothing). So there's nothing to reuse -- wrote needle_haystack.py from scratch, using a randomized secret code per trial instead of a fixed needle sentence so the model can't just have it memorized. 10 unit tests pass, no GPU needed for any of this part.

Wrote run_accuracy_sweep.py too but can't actually run it yet -- no GPU on my laptop, and I'm not installing vllm+torch locally just to have it sit there. It's grounded in the fork's actual current LLM()/SamplingParams API though, not from memory. Real run happens once this is synced to the HPC cluster.
