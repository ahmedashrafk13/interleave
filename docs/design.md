# Design notes

This file explains how the parts fit together and why they are the way they are. The code is meant
to be read next to it; module names are given in brackets.

## One iteration

`Engine.step` [engine.py] does the following, and nothing else drives the model:

1. The scheduler picks the tokens to compute [scheduler.py].
2. The runner turns that plan into tensors and runs the model once [runner.py, model.py].
3. One token is sampled for every sequence whose last known token was computed [sampling.py].
4. Finished sequences give their blocks back.

A sequence is a list of tokens and a counter, `num_computed`. The tokens after the counter still
need KV entries. This one rule covers every phase:

| State | Tokens left to compute |
|---|---|
| decoding | exactly 1 |
| prefilling | more than 1, taken in chunks |
| resumed after preemption | everything that is not in the prefix cache, output included |
| speculating | 1 plus the drafted tokens |

## The scheduler

Each iteration has a token budget (`max_tokens_per_step`, default 256).

1. Every decoding sequence gets its token (and its draft, if there is one).
2. Waiting requests are admitted in arrival order while a seat is free and their whole prompt fits
   in free blocks.
3. What is left of the budget goes to prefills, oldest first. A prompt that does not fit is cut
   and continues in the next iteration.

Decodes come first so that a long prompt cannot stall the requests that are already streaming.
This is the stall-free schedule of Sarathi-Serve; vLLM uses the same order. The budget trades the
two latencies against each other: a small one keeps the gaps between tokens short, a large one
finishes prompts sooner.

Blocks for the whole prompt are reserved at admission, although chunks are computed over several
iterations. Reserving per chunk would admit more requests, but several half-computed prompts could
then hold all the memory and wait for each other.

When a decoding sequence needs a block and none is free, the most recently arrived sequence is
evicted: its blocks are released and it goes back to the queue, in arrival order. Later its prompt
and the output so far are computed again. The alternative, copying blocks to host memory, avoids
the repeated work but needs a second allocator and transfer scheduling. vLLM also defaults to
recomputation. With prefix caching on, much of an evicted sequence is often still in the cache
when it returns.

The oldest sequence is never evicted for a newer one, and a request whose prompt plus `max_tokens`
exceeds the pool is refused on arrival. Together these guarantee that every request finishes; the
property test in `tests/test_scheduler.py` checks it.

## KV blocks

The allocator [blocks.py] only knows ids and reference counts. The tensors are in [kv_cache.py].

**Prefix cache.** When a block is full and computed, it is published under a SHA-256 hash of its
tokens and the hash of the block before it. A new request looks up its own chain and takes over
the blocks it finds. The adapter name and an optional `cache_salt` seed the chain, because KV
entries computed under one adapter are wrong for another, and because a shared cache lets one
tenant find out by timing what another has sent. Released blocks keep their contents and stay in
the map until they are handed out again, so the free list is also the LRU list. The end of a
sequence is evicted before its beginning, since beginnings are what requests share.

**Copy-on-write.** A block may be written only by its sole owner and only before it is published.
Two cases break that rule and get a private copy first:

* A request with `n > 1` computes its prompt once. The outputs share all of its blocks, including
  the partly filled last one, until each of them appends.
* If the whole prompt is cached, its last token must still be computed to get logits, and that
  write would land in a published block.

vLLM avoids the second case by recomputing the whole last block, and has no copy-on-write in its
current prefix cache. Copying costs one block copy and saves up to 15 tokens of prefill.

**Reading.** Without a custom kernel, attention cannot follow a block table. The runner gathers
each sequence's blocks into contiguous memory on every layer. For this model that is 24 KB per
token in fp32, small next to the weights that each iteration reads anyway. For a larger model or
long contexts this copy would dominate, and a paged attention kernel, as in vLLM, would be needed.

## Batching different things together

All scheduled tokens go through the network as one flat list. Norms, projections and MLPs do not
care which request a row belongs to. Attention does, so it runs once for each group of sequences
that contribute the same number of tokens: usually one call for all decodes and one per prompt
chunk. Orca calls this selective batching. Padding a 200-token chunk and 15 single tokens to one
rectangle would waste most of the work.

LoRA works on the same flat list. The base projection runs on all rows, then each adapter adds
`x A B` to its own rows.

Qwen2.5-0.5B has 14 query heads and 2 key/value heads. The usual code repeats the keys and values
seven times. Here the seven query heads that share a key head are laid out as extra query
positions, which gives the same result without the copies.

## Sampling

The random number for a token is a function of the request's seed, the output index and the
position. There is no shared generator, so other requests, evictions and speculation cannot
change a seeded output.

Speculation uses prompt lookup: the last two or three tokens are searched for in the text so far
and what followed them is proposed. The model scores the whole draft in one pass, and each
position is sampled as usual. Draft tokens are kept up to the first one that differs from the
sample. No acceptance probability is involved, so the output distribution is exactly the model's.

## Number formats

The model computes in one dtype, and `--quantization` changes only how the weights of the
attention and MLP projections are stored. int8 keeps one scale per output row. int4 keeps one per
group of 32 weights and packs two weights into a byte. Both are expanded to the compute dtype just
before each matrix product, so they save memory and cost time. Fast quantized inference needs
kernels that work on the packed weights directly, as in llama.cpp.

fp16 is the usual choice for serving, but not on every GPU. The GTX 1650 has no tensor cores, and
PyTorch's fp16 matrix product on it takes several times as long as fp32 for a chunk of 256 tokens
(`results/matmul.json`). When no `--dtype` is given on a GPU, the server times one product in each
format at start-up and takes the faster one. fp32 doubles the memory for weights and KV blocks.

Windows adds a trap: when GPU memory runs out, the driver moves some of it to system memory instead
of failing, and everything becomes many times slower. The engine therefore limits itself to 90% of
the card, so that running out is an error.

## Constrained decoding

A pattern is compiled to a DFA over UTF-8 bytes [constrain/regex.py]. A token is allowed in a
state if feeding its bytes does not reach the dead state. The mask for a state is built on first
use and then cached [constrain/grammar.py]. The vocabulary is stored as a trie and numpy walks it
one level at a time, which costs about a millisecond per state (`results/masks.json`).

JSON schemas become regular expressions first, as in Outlines [constrain/json_schema.py]. This is
simple and fast at run time but cannot describe recursive schemas. Those are refused, and so is
every keyword that is not implemented. A grammar engine such as XGrammar handles recursion with a
pushdown automaton; that is the main thing given up here.

The mask guarantees that the text so far can be completed. It does not guarantee that it is
completed: if `max_tokens` runs out first, `finish_reason` is `length` and the JSON is cut off.

## Threads

The engine runs on one thread. HTTP handlers run on the asyncio loop and talk to it through an
inbox that is emptied between iterations. Outputs come back with one loop callback per iteration.
Nothing else is shared, so there are no locks in the scheduler. When a client disconnects, the
response generator is closed, which posts an abort; the blocks are free before the next iteration.

If an iteration raises, all current requests fail with an error and the server carries on. Blocks
are published only after a successful forward pass, so a half-written block is never reused.
