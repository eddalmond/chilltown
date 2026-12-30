# Context size: measured ceiling on .76 (2026-12-30)

## Correction: KV cache is 84 KB/token, not 943 KB
The earlier figure used `attention.head_count` (16) instead of
`attention.head_count_kv` (2). From the GGUF:
41 blocks x 2 KV heads x (256 key + 256 value) x 2 bytes = 83,968 B/token.

| ctx    | f16 KV  | q8_0 KV |
|--------|---------|---------|
| 8192   | 0.69 GB | 0.34 GB |
| 12288  | 1.03 GB | 0.52 GB |
| 32768  | 2.75 GB | 1.38 GB |
| 65536  | 5.50 GB | 2.75 GB |
| 131072 | 11.00 GB| 5.50 GB |

KV was never the binding constraint. GTT at 12288 is 15.5/24 GB.

## Load test: all sizes load, only small ones work
Each size was a clean server start (exact /proc/PID/exe match), then a real
prompt through /completion with cache_prompt=false.

| ctx    | loads? | load time | slot n_ctx | RSS    | GTT    | prompt work?       |
|--------|--------|-----------|------------|--------|--------|--------------------|
| 12288  | yes    | 14 s      | 12288      | 10.1 GB| 15.5 GB| YES 11.7k in 118 s |
| 32768  | yes    | 14-17 s   | 32768      | 12.1 GB| 15.9 GB| NO - stalls        |
| 65536  | yes    | 61 s      | 65536      | 7.0 GB | 16.9 GB| not tested         |
| 131072 | yes    | 137 s     | 131072     | 4.0 GB | 18.6 GB| NO - zero progress |

## The actual failure mode is NOT memory
A stall looks like: slot reports `n_prompt_tokens: 2048`,
`n_prompt_tokens_processed: 0`, one core at 100%, all other cores idle,
MemAvailable ~10 GB, swap flat. It ran 21 minutes of CPU with 0 progress.

That is a single-threaded prompt-processing stall at 2048 (the batch size),
not thrashing and not OOM. 131072: 9 minutes, 0 tokens processed.
32768: a ~6k prompt hit a 560 s client timeout with 0 processed.

Control: the same 11.7k prompt at 12288 completed in 118 s and answered
correctly. A 4-token prompt at 12288 gives 8.31 tok/s. So the box is healthy;
large-context prompt processing is what wedges.

## Speed cost of long prompts (ctx=12288)
- 4-token prompt:      4.8 s, 8.31 tok/s gen
- 11715-token prompt:  118 s, 0.27 tok/s gen (~1.0 min per generated token)

So even at 12288 a prompt that fills the window costs ~2 min and then
generates at ~0.3 tok/s. Practical working prompt: a few thousand tokens.

## Consequence for ChillTown agent jobs
Do not raise `context_tokens` past 12288. The real fix for long agent runs is
to keep prompts small (search_files, read_file start_line, headroom warning),
which is already in place.

## Bugs found while measuring
1. `agent.py` loop guard used `max_prompt_tokens` (never passed by the worker,
   defaults to 4096) as `4096 * max_steps // 4`. With max_steps=4 that is a
   4096-token total budget, so job 13 broke out after one step with an empty
   diff and still reported `state: done`. Now keyed to the live
   `last_prompt_tokens` vs `context_tokens * 0.9` when context_tokens is set.
2. `qwen4-server.sh` had a duplicate `NCMOE="${NCMOE:-2}"` below the header
   that overrode the documented default of 4 whenever NCMOE was unset.
3. `qwen4-server.sh` header carried the wrong 943 KB/token maths.
4. A leftover headless Chrome (CDP 9222, /tmp/cdp-profile) held 601 MB, and
   Ollama held nomic-embed-text (302 MB) idle. Both reclaimed.
