# fp8-kv-decode

Work in progress. I'm building a fix for the FP8 KV-cache accuracy regression in vLLM (`--kv-cache-dtype fp8`), using two-level FP32 accumulation, and trying to land it upstream.

Nothing runnable yet — starting with a harness that reproduces the accuracy drop before touching the fix itself. More here as it takes shape.
