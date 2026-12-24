"""Do we generate the same tokens as Hugging Face transformers?

For every prompt, transformers generates greedily and records the gap between its two best logits
at each step. Interleave then generates for the same prompt, alone and inside a full batch. Where
the outputs part ways, the gap at that step says whether the choice was a rounding-sized coin flip
or a real disagreement. One dtype takes several minutes, so results are saved after each.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import torch

from common import DATA, MODEL, RESULTS, environment, peak_gpu_mb, percentile, save
from interleave.config import EngineConfig
from interleave.engine import DTYPES, Engine
from interleave.request import Request, SamplingParams
from interleave.tokenizer import Tokenizer
from server import prioritize

NEW_TOKENS = 64


def prompts(count: int) -> list[list[int]]:
    """ARC-Easy questions in the chat template, from the end of the file so that they do not
    overlap with the ones used in quality.py."""
    import pyarrow.parquet as pq

    tokenizer = Tokenizer(MODEL)
    rows = pq.read_table(DATA / "arc_easy_test.parquet").to_pylist()[-count:]
    return [
        tokenizer.encode(tokenizer.render_chat([{"role": "user", "content": row["question"]}]))
        for row in rows
    ]


def reference(inputs: list[list[int]], dtype: torch.dtype) -> list[dict[str, Any]]:
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).cuda().eval()
    out: list[dict[str, Any]] = []
    for ids in inputs:
        result = model.generate(
            torch.tensor([ids], device="cuda"),
            attention_mask=torch.ones(1, len(ids), dtype=torch.long, device="cuda"),
            max_new_tokens=NEW_TOKENS,
            min_new_tokens=NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.0,
            output_logits=True,
            return_dict_in_generate=True,
        )
        # `min_new_tokens` hides end-of-text tokens from the choice, so rank without them too.
        logits = torch.cat(result.logits).float()
        eos = list(Tokenizer(MODEL).eos_ids) if not out else out[0]["eos"]
        logits[:, eos] = float("-inf")
        best = logits.topk(2).values
        out.append(
            {
                "tokens": result.sequences[0, len(ids) :].tolist(),
                "gaps": (best[:, 0] - best[:, 1]).tolist(),
                "eos": eos,
            }
        )
    del model
    torch.cuda.empty_cache()
    return out


def compare(expected: list[dict[str, Any]], actual: list[list[int]]) -> dict[str, Any]:
    splits = []
    for i, (want, got) in enumerate(zip(expected, actual, strict=True)):
        for step, (a, b) in enumerate(zip(want["tokens"], got, strict=True)):
            if a != b:
                splits.append({"prompt": i, "step": step, "gap": round(want["gaps"][step], 5)})
                break
    return {
        "prompts": len(expected),
        "identical": len(expected) - len(splits),
        "divergences": splits,
        "largest_gap_at_divergence": max((s["gap"] for s in splits), default=None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=int, default=50)
    parser.add_argument("--dtypes", nargs="+", choices=list(DTYPES), default=["fp32", "fp16"])
    args = parser.parse_args()
    prioritize()
    inputs = prompts(args.prompts)
    torch.cuda.set_per_process_memory_fraction(0.9)
    path = RESULTS / "parity.json"
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    payload |= {"environment": environment(), "new_tokens": NEW_TOKENS}
    for name in args.dtypes:
        dtype = DTYPES[name]
        expected = reference(inputs, dtype)
        gaps = [g for r in expected for g in r["gaps"]]
        config = EngineConfig(num_blocks=2048, max_model_len=1024, max_num_seqs=16)
        engine = Engine.from_pretrained(MODEL, config, dtype=dtype)
        ban = "end-of-text tokens are excluded on both sides"
        original = engine.runner.run

        def run(plan: Any, original: Any = original, eos: Any = expected[0]["eos"]) -> Any:
            logits, rows = original(plan)
            logits[:, eos] = float("-inf")
            return logits, rows

        engine.runner.run = run  # type: ignore[method-assign]
        params = SamplingParams(max_tokens=NEW_TOKENS, ignore_eos=True)
        requests = [Request(f"alone-{i}", ids, params) for i, ids in enumerate(inputs)]
        alone = [engine.generate([r])[r.id][0] for r in requests]
        requests = [Request(f"batch-{i}", ids, params) for i, ids in enumerate(inputs)]
        together = engine.generate(requests)
        batched = [together[r.id][0] for r in requests]
        payload[name] = {
            "peak_gpu_mb": peak_gpu_mb(),
            "note": ban,
            "alone_vs_transformers": compare(expected, alone),
            "batch16_vs_transformers": compare(expected, batched),
            "batch16_vs_alone": sum(a == b for a, b in zip(alone, batched, strict=True)),
            "transformers_top2_gap": {
                "p1": percentile(gaps, 1),
                "p5": percentile(gaps, 5),
                "p50": percentile(gaps, 50),
                "exact_ties": sum(g == 0 for g in gaps),
                "steps": len(gaps),
            },
        }
        print(name, {k: v for k, v in payload[name].items() if k != "note"})
        del engine, original, run
        torch.cuda.empty_cache()
        save("parity", payload)


if __name__ == "__main__":
    main()
