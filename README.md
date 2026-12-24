# interleave

Language models are slow to serve one request at a time. Most of a GPU's work per token is the same
whether it advances one conversation or sixteen, so a server has to batch, but requests arrive at
different moments and stop at different lengths. interleave is a small inference server that shows
how systems such as vLLM solve this: requests join and leave the batch between any two tokens, their
attention caches live in fixed-size blocks like pages of memory, and common prompt prefixes are
computed once. It loads Qwen2.5 and Qwen3 weights into its own model code and speaks the OpenAI
API. It was measured on a laptop with a 4 GB GTX 1650.

![Static and continuous batching of the same eight requests](docs/img/timeline.png)

## Results

**Twice the output under load.** At three requests per second, continuous batching produced 156
tokens per second and static batching 75. The slowest 5% of users waited 4.7 seconds or more for
their first word instead of 66.

| Requests per second | Batching | Tokens per second | First token, median | First token, p95 | Gap between tokens, p95 |
|---|---|---|---|---|---|
| 1 | static | 50.7 | 5.82 s | 10.55 s | 123 ms |
| 1 | continuous | 51.8 | 0.24 s | 0.67 s | 167 ms |
| 2 | static | 68.6 | 30.93 s | 61.56 s | 172 ms |
| 2 | continuous | 130.4 | 3.18 s | 7.88 s | 175 ms |
| 3 | static | 75.1 | 36.68 s | 65.52 s | 176 ms |
| 3 | continuous | 155.7 | 2.77 s | 4.71 s | 167 ms |

At one request per second the server is not full, so both finish the same work and only the waiting
differs. The price shows there too: new prompts interrupt running answers, and the gap between
tokens grows.

![Throughput, time to first token and gap between tokens against request rate](docs/img/sweep.png)

**The same tokens as transformers.** For 50 of 50 prompts, 64 greedy tokens in fp32 were identical,
both alone and with 16 requests in a batch.

**Shared prompts are computed once.** With 512 shared tokens before every prompt, the prefix cache
cut the median wait for the first token from 1.46 to 0.22 seconds. Throughput stayed the same,
because that test did not fill the server.

**Chunk size is a trade.** Processing long prompts in pieces of 128 tokens instead of 1024 cut the
worst 1% of gaps between tokens from 0.53 to 0.13 seconds. The median first token came later, after
0.79 instead of 0.49 seconds. Pieces of 32 tokens were too small to keep up.

**Smaller weights were slower on this GPU.** int4 with bf16 shrinks the weights from 1977 to 474 MB,
but decoding a batch of eight fell from 134 to 50 tokens per second and perplexity rose by 14%. Even
fp16 was slower than fp32. int4 is useful here only when memory is the limit.

**llama.cpp is probably faster.** Its only run was thrown out because other programs were using 58%
of the CPU, and it still reached 200 tokens per second. interleave got 137 in fp32 at the same
request rate. There is no valid comparison yet.

Almost all load tests ran once, so small differences mean nothing. All tables, with the state of the
machine, are in [docs/results.md](docs/results.md).

## Quick start

```bash
pip install .
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/qwen2.5-0.5b-instruct
interleave serve models/qwen2.5-0.5b-instruct --name qwen
```

Any OpenAI client works. This asks for JSON that must fit a schema:

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "qwen",
  "messages": [{"role": "user", "content": "Ada Lovelace was born in 1815. Extract name and year."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
    "type": "object", "required": ["name", "year"],
    "properties": {"name": {"type": "string"}, "year": {"type": "integer"}}}}}
}'
```

Without a download, `interleave tiny-model /tmp/tiny` writes a random model that goes through the
same code and answers nonsense. CI starts the server with it. `interleave serve --help` lists the
options, including `--adapter NAME=PATH` for LoRA adapters, which then appear as model names, and
`--quantization int4`.

## How it works

```mermaid
flowchart TD
    client[HTTP clients] <--> server["server.py<br>OpenAI API, SSE"]
    server <-->|inbox, one callback per iteration| engine["engine.py<br>one thread"]
    engine --> scheduler["scheduler.py<br>who computes what next"]
    scheduler --> blocks["blocks.py<br>block ids, refcounts, prefix map"]
    engine --> runner["runner.py<br>plan to tensors"]
    runner --> model["model.py<br>decoder, attention"]
    model <--> cache["kv_cache.py<br>paged tensors"]
    engine --> sampling["sampling.py<br>top-p, seeds"]
    engine --> constrain["constrain/<br>schema, DFA, token masks"]
```

Each iteration, the scheduler picks at most 256 tokens: one for every running request, then chunks
of waiting prompts. The model computes them together. Every request whose newest token was computed
gets its next one, and finished requests leave at once.

The main decisions, with what they cost ([docs/design.md](docs/design.md) has the details):

- **Decodes before prefills, prompts in chunks.** A long prompt cannot freeze the requests that are
  already streaming, but its own first token comes a little later.
- **Recompute instead of swapping.** When blocks run out, the latest arrival is evicted and computed
  again later. Copying its cache to host memory would save that work and need a second allocator.
- **Gather instead of a paged attention kernel.** Blocks are copied into contiguous memory before
  attention. That keeps everything in plain PyTorch. The cost is small for this model and would not
  be for a large one or for long contexts.
- **Schemas become regular expressions, then a byte-level DFA.** Masks are exact and take
  microseconds once cached, but recursive schemas cannot be expressed and are refused.
- **Unsupported means an error.** Unknown request parameters, schema keywords and adapter features
  are rejected with a message instead of being ignored.

## Correctness

| Claim | How it is checked |
|---|---|
| The model code is right | Logits and greedy tokens equal transformers on small Qwen2 and Qwen3 models in CI, and on the real model in `bench/parity.py` |
| LoRA is right | Logits equal PEFT, for plain and rank-stabilized scaling |
| Output does not depend on neighbours | Property test: random traffic with shared prefixes, eviction, chunking, forks and speculation gives the same tokens as each request alone |
| No leaked, doubly freed or wrongly shared blocks | Property tests against a simulated memory in which every slot remembers the exact context that produced it, so a missing copy-on-write is a wrong read |
| Constrained output is valid | The regex engine is compared with Python's `re` on random patterns; random walks through schema automata are checked with `jsonschema` |
| Clients that leave free their memory | End-to-end tests over real sockets, streaming and not |
| The API is compatible | The official `openai` client runs against the server in CI |

The neighbour test holds exactly in fp32 on the CPU. On a GPU, batch shape changes rounding, so
near-ties can fall the other way. None did in the 50 prompts tested in fp32; fp16 was not tested.

## Reproducing the numbers

```bash
pip install -e '.[bench,dev]'
python bench/fetch.py            # pinned model and evaluation files, about 1 GB
python bench/parity.py           # results/parity.json
python bench/quality.py          # results/quality.json
python bench/sweep.py            # results/sweep.json; resumes if interrupted
python bench/ablate.py prefix    # also: memory, chunk
python bench/offline.py          # results/offline.json
python bench/llamacpp.py         # needs a llama.cpp build in bin/llama
python bench/masks.py            # results/masks.json, CPU only
python bench/tables.py && python bench/plots.py
```

[docs/results.md](docs/results.md) is generated from those files and has every table with its spread
and the state of the machine. The load generator is open loop: arrivals follow a Poisson process and
do not wait for answers, and latency counts from the planned arrival. Prompts are slices of
WikiText-2 with lognormal lengths (median 128 tokens in, 64 out).

## Limits

- One GPU and one process. No tensor parallelism, no beam search, no authentication, no TLS.
- The attention gather copies the whole context on every layer and iteration, so long contexts cost
  more than they would with a paged kernel.
- Not compared with vLLM, which does not run on this Windows machine. It should be expected to be
  much faster; this project is for reading.
- Almost every load test ran once. The planned repeats stopped when the laptop crashed with a video
  memory error (0x10E); the cause is not known.
- The laptop was in use during the measurements. Each run records clocks, temperature and the CPU
  load of other programs. Runs where that load had a median above 45% were dropped, whatever their
  result, and are listed in `results/dropped.json`.
- Not measured: the speed of speculation and LoRA, and behaviour under memory pressure on the GPU.
  They are covered by tests only. `bench/offline.py` and `bench/ablate.py memory` would measure them.
- The precision results are about this GPU and these PyTorch kernels, not about quantization in
  general.
- A request that hits `max_tokens` inside a JSON document returns a cut-off document with
  `finish_reason: length`.
- Load tests are synthetic. Nobody uses this in production.

## Sources

- Yu et al., [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), OSDI 2022: iteration-level scheduling, selective batching
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023, and the vLLM docs on [prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html) and [preemption](https://docs.vllm.ai/en/latest/configuration/optimization.html)
- Agrawal et al., [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310), 2024: chunked prefill, stall-free schedules
- Willard and Louf, [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702), 2023: token masks from finite automata
- Saxena, [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding), 2023: speculation without a draft model

MIT license. The Qwen2.5 weights are Apache 2.0 and are not part of this repository.
