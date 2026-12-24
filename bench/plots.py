"""Draw the figures in docs/img from the JSON files in results/."""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, ROOT
from interleave.config import EngineConfig, Policy
from interleave.engine import Engine
from interleave.request import Request, SamplingParams
from interleave.tiny import write_tiny_model

OUT = ROOT / "docs" / "img"
INK, RUST, OLIVE, PAPER_GREY = "#26221f", "#b0492c", "#6f7a34", "#d9d4cc"
STYLE = {
    "sequential": (OLIVE, "s", ":"),
    "static": (RUST, "^", "--"),
    "continuous": (INK, "o", "-"),
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 10.5,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "svg.hashsalt": "interleave",
    }
)


def write(figure: Any, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / f"{name}.png", dpi=160, facecolor="white")
    plt.close(figure)
    print(f"wrote docs/img/{name}.png")


def sweep() -> None:
    runs = json.loads((RESULTS / "sweep.json").read_text(encoding="utf-8"))["runs"]
    panels = [
        ("tokens_per_second", "Output tokens per second", False),
        ("ttft_p95", "Time to first token, p95 (s, log scale)", True),
        ("itl_p95", "Gap between tokens, p95 (s)", False),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), layout="constrained")
    for axis, (key, title, log) in zip(axes, panels, strict=True):
        for policy, (color, marker, line) in STYLE.items():
            groups: dict[float, list[float]] = defaultdict(list)
            for run in runs:
                if run["policy"] == policy:
                    groups[run["rate"]].append(run[key])
            rates = sorted(groups)
            middle = [median(groups[r]) for r in rates]
            below = [m - min(groups[r]) for m, r in zip(middle, rates, strict=True)]
            above = [max(groups[r]) - m for m, r in zip(middle, rates, strict=True)]
            axis.errorbar(
                rates, middle, [below, above], color=color, marker=marker, linestyle=line,
                markersize=5, linewidth=1.5, capsize=3, elinewidth=1, label=policy,
            )  # fmt: skip
        axis.set_title(title)
        axis.set_xlabel("Requests per second")
        axis.set_xscale("log", base=2)
        ticks = sorted({run["rate"] for run in runs})
        axis.set_xticks(ticks, [f"{t:g}" for t in ticks])
        axis.minorticks_off()
        if log:
            axis.set_yscale("log")
            axis.yaxis.set_major_formatter("{x:g}")
        else:
            axis.set_ylim(bottom=0)
        axis.grid(axis="y", color=PAPER_GREY, linewidth=0.6)
    axes[0].legend(frameon=False)
    write(figure, "sweep")


def occupancy(policy: Policy) -> list[list[tuple[int, int]]]:
    """For each request, the (iteration, tokens computed) pairs in which it was in the batch.

    Which request runs in which iteration depends only on the scheduler, so the tiny random model
    on the CPU gives the same picture as a real one.
    """
    lengths = [(20, 30), (12, 6), (30, 10), (8, 18), (16, 8), (40, 14), (10, 24), (24, 6)]
    with tempfile.TemporaryDirectory() as folder:
        config = EngineConfig(
            num_blocks=64, max_num_seqs=4, max_tokens_per_step=24, max_model_len=128, policy=policy
        )
        engine = Engine.from_pretrained(write_tiny_model(Path(folder)), config, device="cpu")
        seen: list[list[tuple[int, int]]] = [[] for _ in lengths]
        step = 0

        def record(plan: Any, _: float) -> None:
            for item in plan.items:
                seen[int(item.seq.request.id)].append((step, len(item.tokens)))

        engine.on_step = record
        for i, (prompt, output) in enumerate(lengths):
            params = SamplingParams(max_tokens=output, ignore_eos=True)
            engine.add(Request(str(i), [i + 1] * prompt, params))
        while engine.has_work:
            engine.step()
            step += 1
    return seen


def timeline() -> None:
    policies: tuple[Policy, ...] = ("static", "continuous")
    data = {policy: occupancy(policy) for policy in policies}
    figure, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, layout="constrained")
    for axis, policy in zip(axes, policies, strict=True):
        for request, steps in enumerate(data[policy]):
            for kind, color in ((True, RUST), (False, INK)):
                bars = [(s, 0.92) for s, tokens in steps if (tokens > 1) == kind]
                axis.broken_barh(bars, (request - 0.32, 0.64), color=color)
        total = 1 + max(steps[-1][0] for steps in data[policy])
        axis.axvline(total, color=INK, linewidth=0.8, linestyle=":")
        axis.set_title(f"{policy} batching: 8 requests, 4 seats, done after {total} iterations")
        axis.set_ylabel("request")
        axis.set_yticks(range(8))
        axis.invert_yaxis()
    axes[1].set_xlabel("model iteration")
    axes[0].bar(0, 0, color=RUST, label="prompt chunk")
    axes[0].bar(0, 0, color=INK, label="one token")
    axes[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    write(figure, "timeline")


if __name__ == "__main__":
    timeline()
    if (RESULTS / "sweep.json").exists():
        sweep()
