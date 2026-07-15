2026-07-14 — starting this. Goal: reproduce the FP8 KV-cache accuracy regression vLLM's own blog post documents (91% -> 13% on needle-in-a-haystack at long context), then fix it with two-level FP32 accumulation and try to get it upstream. Forked vllm-project/vllm today. Reading the attention backends before writing anything.

Found the real target: vllm/v1/attention/ops/triton_unified_attention.py. The FlashAttention backend just calls out to the external flash-attn package for the actual FP8 matmul, so I can't fix anything there without patching a dependency I don't control. Triton backend is pure vLLM code and already has an fp32 accumulator, so the fix needs to change how/when it applies scales, not bolt on fp32 accumulation from scratch like I originally assumed.

Also: vLLM's root has an AGENTS.md that requires disclosing AI assistance in the PR description and forbids "pure code-agent PRs." Good to know before I write anything client-facing later.

No long-context accuracy test exists anywhere in the repo (checked for needle/niah/ruler, nothing). So there's nothing to reuse -- wrote needle_haystack.py from scratch, using a randomized secret code per trial instead of a fixed needle sentence so the model can't just have it memorized. 10 unit tests pass, no GPU needed for any of this part.

Wrote run_accuracy_sweep.py too but can't actually run it yet -- no GPU on my laptop, and I'm not installing vllm+torch locally just to have it sit there. It's grounded in the fork's actual current LLM()/SamplingParams API though, not from memory. Real run happens once this is synced to the HPC cluster.

Went and actually read the vLLM blog post (Kübler/Kurtić et al, April 22 2026) instead of trusting my own paraphrase of it. Good thing I did, a few things were off:

- Two-level accumulation is NOT something to invent, it already exists for the FA3 CUDA backend, implemented in the external flash-attention repo (PR #104), borrowed from SageAttention2. vLLM just turned it on by default there.
- The blog never mentions the Triton backend at all. So that's the actual gap: Triton has no equivalent fix. This matches what I found reading the code -- triton_unified_attention.py already has fp32 accumulators but I don't yet know if that's the same fix or a different problem. Need to go read how SageAttention2 actually does the correction before I touch the kernel.
- The granularity in the real fix is per-KV-head scales, not "per-channel key / per-token value" like I'd assumed going in. That per-channel/per-token idea exists in vLLM but as a separate thing (fp8_per_token_head mode).
- Real numbers to cite: 91% -> 13% -> 89% on 128k needle-in-a-haystack, Llama-3.1-8B, H100, FA3 backend.

So the actual pitch is now: port the SageAttention2-style two-level accumulation fix (already proven in flash-attention#104) to vLLM's Triton backend, which has nothing like it. Cleaner scope than what I started with.
