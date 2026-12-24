from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_FAST = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 2, 5)
_SLOW = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2.5, 5, 10, 20, 40, 80)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()

        def histogram(name: str, text: str, buckets: tuple[float, ...]) -> Histogram:
            return Histogram(f"interleave_{name}", text, buckets=buckets, registry=self.registry)

        def gauge(name: str, text: str) -> Gauge:
            return Gauge(f"interleave_{name}", text, registry=self.registry)

        def counter(name: str, text: str, labels: tuple[str, ...] = ()) -> Counter:
            return Counter(f"interleave_{name}", text, labels, registry=self.registry)

        self.ttft = histogram("time_to_first_token_seconds", "Arrival to first token", _SLOW)
        self.itl = histogram("inter_token_latency_seconds", "Gap between tokens", _FAST)
        self.queue_time = histogram("queue_time_seconds", "Arrival to first scheduled", _SLOW)
        self.e2e = histogram("request_duration_seconds", "Arrival to finish", _SLOW)
        self.step = histogram("step_duration_seconds", "One model iteration", _FAST)
        self.waiting = gauge("requests_waiting", "Sequences queued for admission")
        self.running = gauge("requests_running", "Sequences in the current batch")
        self.blocks_used = gauge("kv_blocks_used", "KV blocks referenced by a sequence")
        self.blocks_cached = gauge("kv_blocks_cached", "KV blocks holding a reusable prefix")
        self.blocks_total = gauge("kv_blocks_total", "KV blocks in the pool")
        self.gpu_memory = gauge("gpu_memory_peak_bytes", "Most GPU memory ever reserved")
        self.preemptions = counter("preemptions", "Sequences evicted for lack of blocks")
        self.prompt_tokens = counter("prompt_tokens", "Prompt tokens of admitted requests")
        self.cached_tokens = counter("prefix_cache_hit_tokens", "Prompt tokens served from cache")
        self.output_tokens = counter("generated_tokens", "Tokens generated")
        self.draft_tokens = counter("draft_tokens", "Speculative tokens proposed")
        self.accepted_tokens = counter("draft_tokens_accepted", "Speculative tokens accepted")
        self.finished = counter("requests_finished", "Finished sequences", ("reason",))
