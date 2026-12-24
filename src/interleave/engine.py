"""The synchronous core: one call to `step` runs one model iteration."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from interleave.config import EngineConfig, Quantization
from interleave.constrain.grammar import GrammarCompiler, TokenTable
from interleave.lora import LoraAdapter
from interleave.metrics import Metrics
from interleave.model import Decoder, load_model, lora_shapes
from interleave.request import FinishReason, Request, Sequence
from interleave.runner import ModelRunner
from interleave.sampling import Draw, sample, uniform_for
from interleave.scheduler import ScheduledTokens, Scheduler, StepPlan
from interleave.speculative import prompt_lookup
from interleave.tokenizer import TextStream, Tokenizer


@dataclass(frozen=True)
class Output:
    """What one sequence produced in one iteration."""

    request: Request
    index: int
    tokens: list[int]
    text: str
    finish_reason: FinishReason | None


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def fastest_dtype(device: torch.device) -> torch.dtype:
    """fp16 if this device multiplies matrices faster in it, else fp32.

    Half precision is usually the faster choice on a GPU, but not always. On a GTX 1650, which has
    no tensor cores, PyTorch's fp16 product is about four times slower than fp32. Timing one
    product is more reliable than a list of device names.
    """
    if device.type != "cuda":
        return torch.float32
    seconds = {}
    for dtype in (torch.float16, torch.float32):
        a = torch.zeros(256, 1024, device=device, dtype=dtype)
        b = torch.zeros(4096, 1024, device=device, dtype=dtype)
        for _ in range(3):  # the first calls include kernel loading
            torch.nn.functional.linear(a, b)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(5):
            torch.nn.functional.linear(a, b)
        torch.cuda.synchronize(device)
        seconds[dtype] = time.perf_counter() - start
    return min(seconds, key=lambda dtype: seconds[dtype])


class Engine:
    def __init__(self, model: Decoder, tokenizer: Tokenizer, config: EngineConfig) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.runner = ModelRunner(model, config)
        self.scheduler = Scheduler(config, self._draft if config.max_draft_tokens else None)
        self.metrics = Metrics()
        self.metrics.blocks_total.set(config.num_blocks)
        self.grammars = GrammarCompiler(
            TokenTable(tokenizer.token_bytes, model.config.vocab_size, tokenizer.eos_ids)
        )
        self.on_step: Callable[[StepPlan, float], None] | None = None
        self._requests: dict[str, list[Sequence]] = {}

    @classmethod
    def from_pretrained(
        cls,
        path: Path,
        config: EngineConfig,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        quantization: Quantization = "none",
        adapters: dict[str, Path] | None = None,
    ) -> Engine:
        where = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if where.type == "cuda":
            # Near the limit, the Windows driver moves GPU memory to system RAM instead of
            # failing, and everything becomes many times slower. An error is easier to notice.
            torch.cuda.set_per_process_memory_fraction(0.9, where.index or 0)
        dtype = dtype or fastest_dtype(where)
        model = load_model(path, where, dtype, config.max_model_len, quantization)
        engine = cls(model, Tokenizer(path), config)
        for name, adapter in (adapters or {}).items():
            engine.load_adapter(name, adapter)
        return engine

    def load_adapter(self, name: str, path: Path) -> None:
        weight = self.runner.model.embed_tokens.weight
        shapes = lora_shapes(self.runner.model.config)
        adapter = LoraAdapter.load(name, path, shapes, weight.device, weight.dtype)
        self.runner.adapters[name] = adapter

    @property
    def has_work(self) -> bool:
        return bool(self._requests)

    def add(self, request: Request) -> None:
        if request.id in self._requests:
            raise ValueError(f"duplicate request id {request.id!r}")
        if request.adapter is not None and request.adapter not in self.runner.adapters:
            raise ValueError(f"unknown adapter {request.adapter!r}")
        if max(request.prompt) >= self.runner.model.config.vocab_size or min(request.prompt) < 0:
            raise ValueError("prompt contains token ids outside the vocabulary")
        seq = self.scheduler.add(request)
        seq.stream = TextStream(self.tokenizer, request.params.stop)
        self._requests[request.id] = [seq]

    def abort(self, request_id: str, reason: FinishReason = FinishReason.ABORT) -> None:
        """Drop a request and free its memory. Unknown ids are ignored: it may just have ended."""
        for seq in self._requests.pop(request_id, []):
            if seq.finish_reason is None:
                self._finish(seq, reason)

    def abort_all(self, reason: FinishReason) -> list[Request]:
        requests = [seqs[0].request for seqs in self._requests.values()]
        for request in requests:
            self.abort(request.id, reason)
        return requests

    @torch.inference_mode()
    def step(self) -> list[Output]:
        began = time.perf_counter()
        plan = self.scheduler.schedule()
        for item in plan.items:
            request = item.seq.request
            if request.first_scheduled is None:
                request.first_scheduled = began
                self.metrics.queue_time.observe(began - request.arrival)
                self.metrics.prompt_tokens.inc(len(request.prompt))
                self.metrics.cached_tokens.inc(request.cached_tokens)
        outputs: list[Output] = []
        if plan.items:
            logits, rows = self.runner.run(plan)
            for item in plan.items:
                self.scheduler.advance(item.seq, len(item.tokens) - item.num_draft)
            outputs = self._sample(logits, rows)
        elif plan.copies:
            self.runner.cache.copy_blocks(plan.copies)
        self._observe(plan, time.perf_counter() - began)
        return outputs

    def generate(self, requests: list[Request]) -> dict[str, list[list[int]]]:
        """Run requests to completion offline. Returns output token ids per request and output."""
        out: dict[str, list[list[int]]] = {r.id: [[] for _ in range(r.params.n)] for r in requests}
        for request in requests:
            self.add(request)
        while self.has_work:
            for output in self.step():
                if output.request.id in out:
                    out[output.request.id][output.index].extend(output.tokens)
        return out

    def _draft(self, seq: Sequence, limit: int) -> list[int]:
        draft = prompt_lookup(seq.tokens, limit)
        grammar = seq.request.params.grammar
        if grammar is None:
            return draft
        state = seq.grammar_state
        for i, token in enumerate(draft):
            state = grammar.advance(state, token)
            if state == 0:
                return draft[:i]
        return draft

    def _sample(self, logits: Tensor, rows: list[tuple[ScheduledTokens, int]]) -> list[Output]:
        work: list[tuple[Sequence, list[int]]] = []
        picks: list[int] = []
        draws: list[Draw] = []
        for item, first_row in rows:
            draft = item.tokens[len(item.tokens) - item.num_draft :]
            seqs = [item.seq]
            if item.seq.pending_forks:
                children = self.scheduler.fork(item.seq)
                for child in children:
                    child.stream = TextStream(self.tokenizer, child.request.params.stop)
                self._requests[item.seq.request.id].extend(children)
                seqs += children
            for seq in seqs:
                work.append((seq, draft))
                picks.extend(range(first_row, first_row + 1 + len(draft)))
                draws.extend(self._draws(seq, draft))
        if not work:
            return []
        if picks != list(range(len(picks))):
            logits = logits[torch.tensor(picks, device=logits.device)]
        tokens = sample(logits, draws)
        now = time.perf_counter()
        outputs = []
        at = 0
        for seq, draft in work:
            outputs.append(self._accept(seq, draft, tokens[at : at + 1 + len(draft)], now))
            at += 1 + len(draft)
        return outputs

    @staticmethod
    def _draws(seq: Sequence, draft: list[int]) -> list[Draw]:
        """One draw per logits row. Row j assumes the first j draft tokens were accepted."""
        params, state = seq.request.params, seq.grammar_state
        out = []
        for j in range(1 + len(draft)):
            mask = None
            if params.grammar is not None:
                if j:
                    state = params.grammar.advance(state, draft[j - 1])
                mask = params.grammar.mask(state)
            u = 0.0
            if params.temperature > 0:
                u = uniform_for(seq.request.seed, seq.index, seq.num_output + j)
            out.append(Draw(params.temperature, params.top_p, u, mask))
        return out

    def _accept(self, seq: Sequence, draft: list[int], sampled: list[int], now: float) -> Output:
        """Append sampled tokens up to and including the first one that contradicts the draft.

        A draft token is kept only when the model, sampling as it would have anyway, picked the
        same token. That makes speculation exact for greedy and for random sampling.
        """
        assert seq.stream is not None
        params = seq.request.params
        text = ""
        accepted: list[int] = []
        reason = None
        for j, token in enumerate(sampled):
            seq.tokens.append(token)
            accepted.append(token)
            is_eos = token in self.tokenizer.eos_ids
            if is_eos and (params.grammar is not None or not params.ignore_eos):
                reason = FinishReason.STOP
                break
            text += seq.stream.push(token)
            if params.grammar is not None:
                seq.grammar_state = params.grammar.advance(seq.grammar_state, token)
            if seq.stream.stopped:
                reason = FinishReason.STOP
                break
            if seq.num_output >= params.max_tokens:
                reason = FinishReason.LENGTH
                break
            if j < len(draft) and token != draft[j]:
                break
        self.scheduler.advance(seq, len(accepted) - 1)
        self._observe_tokens(seq, len(accepted), now)
        if draft:
            self.metrics.draft_tokens.inc(len(draft))
            self.metrics.accepted_tokens.inc(len(accepted) - 1)
        if reason is not None:
            text += seq.stream.finish()
            self._finish(seq, reason)
            if seq.request.unfinished == 0:
                del self._requests[seq.request.id]
        return Output(seq.request, seq.index, accepted, text, reason)

    def _finish(self, seq: Sequence, reason: FinishReason) -> None:
        self.scheduler.finish(seq)
        seq.finish_reason = reason
        seq.request.unfinished -= 1
        self.metrics.finished.labels(reason.value).inc()
        self.metrics.e2e.observe(time.perf_counter() - seq.request.arrival)

    def _observe_tokens(self, seq: Sequence, count: int, now: float) -> None:
        self.metrics.output_tokens.inc(count)
        if seq.last_token_time is None:
            self.metrics.ttft.observe(now - seq.request.arrival)
        else:
            # Tokens accepted from one draft arrive together; the client waits once.
            self.metrics.itl.observe(now - seq.last_token_time)
        seq.last_token_time = now

    def _observe(self, plan: StepPlan, seconds: float) -> None:
        self.metrics.step.observe(seconds)
        self.metrics.preemptions.inc(len(plan.preempted))
        self.metrics.waiting.set(len(self.scheduler.waiting))
        self.metrics.running.set(len(self.scheduler.running))
        self.metrics.blocks_used.set(self.scheduler.allocator.num_used)
        self.metrics.blocks_cached.set(self.scheduler.allocator.num_cached)
        if self.runner.device.type == "cuda":
            self.metrics.gpu_memory.set(torch.cuda.max_memory_reserved(self.runner.device))
        if self.on_step is not None:
            self.on_step(plan, seconds)
