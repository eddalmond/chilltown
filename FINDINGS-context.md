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

## Is prompt processing single-threaded? NO -- it is GPU-bound

The earlier note in this file said prompt processing stalled on one core. That
was wrong. Measured properly:

- /proc/PID/task/* CPU deltas across one 4008-token prompt: **all 16 threads
  did work** (0.4 s each) plus the main thread (4.8 s). Threading works.
- But total CPU across 32.6 s of wall time was only **11.1 s = 0.3 cores**.
  The server is not compute-bound on CPU; it is *waiting*.
- /proc/PID/wchan during the request: `dma_fence_default_wait` and
  `drm_syncobj_wait` for the whole run. Zero disk reads. Load 0.3.
- gpu_busy_percent: **mean 91%, peak 99%** for the entire 33.6 s.

So the iGPU (RDNA2, 8 CU) is the bottleneck. Every CPU-side knob is a no-op:

| knob                    | prompt tok/s |
|-------------------------|--------------|
| baseline ncmoe=4 t=16   | 122.6 |
| ncmoe=8                 | 117.2 |
| ncmoe=12                | 108.2 |
| threads=4               | 118.3 |
| threads=8               | 117.8 |
| threads=32              | 117.9 |
| ubatch=256              | 117.6 |
| ubatch=1024             | 121.0 |

All within noise. More threads just queue behind the same GPU fence. Moving
more MoE layers to CPU makes it slightly worse, not better -- the iGPU is not
starved of work, it is saturated.

**Answer to "can we use more than one core":** we already do. The limit is not
cores, it is the 8-CU iGPU's throughput on these matmuls. The only things that
would actually move prompt throughput are a discrete GPU, a smaller model, or
fewer prompt tokens.

## Practical consequence
Keep prompts small. 4008 tokens costs ~33 s to ingest; 11715 tokens cost 118 s
and then generate at 0.27 tok/s. The real fix for agent runs is fewer tokens in
the window (edit_file, result caps, search-first), not more context.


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
