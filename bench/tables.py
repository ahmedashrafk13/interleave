"""Write docs/results.md from the JSON files in results/, so that no number is copied by hand."""

from __future__ import annotations

import json
from collections.abc import Iterable
from statistics import median
from typing import Any

from common import RESULTS, ROOT

Run = dict[str, Any]


def load(name: str) -> Run:
    out: Run = json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
    return out


def table(header: list[str], rows: Iterable[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def spread(values: list[float], digits: int = 2, scale: float = 1) -> str:
    """Median with the smallest and largest repeat."""
    low, mid, high = (f"{v * scale:.{digits}f}" for v in (min(values), median(values), max(values)))
    return mid if low == high else f"{mid} ({low} to {high})"


def grouped(runs: list[Run], *keys: str) -> dict[tuple[Any, ...], list[Run]]:
    out: dict[tuple[Any, ...], list[Run]] = {}
    for run in runs:
        out.setdefault(tuple(run[k] for k in keys), []).append(run)
    return out


def repeats(groups: dict[tuple[Any, ...], list[Run]]) -> str:
    sizes = sorted({len(group) for group in groups.values()})
    return f"\nRuns per row: {' or '.join(map(str, sizes))}. "


def column(runs: list[Run], key: str, digits: int = 2, scale: float = 1) -> str:
    return spread([run[key] for run in runs], digits, scale)


LATENCY_HEADER = ["tokens/s", "TTFT p50 (s)", "TTFT p95 (s)", "ITL p50 (ms)", "ITL p95 (ms)"]


def latency(runs: list[Run]) -> list[str]:
    return [
        column(runs, "tokens_per_second", 1),
        column(runs, "ttft_p50"),
        column(runs, "ttft_p95"),
        column(runs, "itl_p50", 0, 1000),
        column(runs, "itl_p95", 0, 1000),
    ]


def conditions(runs: list[Run]) -> str:
    """One line on what else the machine was doing."""

    def across(key: str) -> tuple[float, float, float]:
        cells = [run["machine"][key] for run in runs if key in run["machine"]]
        return (
            min(c["min"] for c in cells),
            median(c["median"] for c in cells),
            max(c["max"] for c in cells),
        )

    clock, heat, other = map(across, ("gpu_clock_mhz", "gpu_temp_c", "cpu_other"))
    peaks = [run["peak_gpu_mb"] for run in runs if "peak_gpu_mb" in run]
    memory = f" Peak GPU memory {max(peaks):.0f} MB." if peaks else ""
    return (
        f"GPU clock {clock[1]:.0f} MHz (lowest sample {clock[0]:.0f}), "
        f"up to {heat[2]:.0f} C. Median CPU load from other programs {other[1]:.0f}% "
        f"(per-second samples from {other[0]:.0f}% to {other[2]:.0f}%).{memory}\n"
    )


def parity() -> str:
    data = load("parity")
    rows = []
    for dtype in (name for name in ("fp32", "fp16", "bf16") if name in data):
        d = data[dtype]
        for key, label in (
            ("alone_vs_transformers", "one request at a time"),
            ("batch16_vs_transformers", "16 at a time"),
        ):
            c = d[key]
            worst = c["largest_gap_at_divergence"]
            rows.append(
                [
                    dtype,
                    label,
                    f"{c['identical']} of {c['prompts']}",
                    "none" if worst is None else f"{worst:g}",
                    f"{d['transformers_top2_gap']['p50']:.2f}",
                    f"{d['transformers_top2_gap']['exact_ties']}"
                    f" of {d['transformers_top2_gap']['steps']}",
                ]
            )
    header = [
        "dtype",
        "interleave ran",
        f"identical over {data['new_tokens']} tokens",
        "largest top-2 gap where they split",
        "median top-2 gap",
        "exact ties",
    ]
    return table(header, rows)


def quality() -> str:
    data = load("quality")
    rows = []
    for name, s in data["schemes"].items():
        speed = s["decode_tokens_per_second"]
        ratio, change = "", ""
        if "perplexity_ratio" in s:
            low, high = s["perplexity_ratio_ci95"]
            ratio = f"{100 * (s['perplexity_ratio'] - 1):+.2f}%"
            ratio += f" [{100 * (low - 1):+.2f}, {100 * (high - 1):+.2f}]"
            low, high = s["accuracy_change_ci95"]
            change = f"{100 * s['accuracy_change']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"
        rows.append(
            [
                name,
                f"{s['weights_mb']:.0f}",
                spread(speed["1"], 1),
                spread(speed["8"], 1),
                spread(s["prefill_tokens_per_second"], 0),
                f"{s['perplexity']:.2f}",
                ratio,
                f"{100 * s['arc_easy_accuracy']:.1f}%",
                change,
            ]
        )
    header = [
        "format", "weights (MB)", "decode tok/s, batch 1", "decode tok/s, batch 8",
        "prefill tok/s", "perplexity", "change vs fp32 [95% CI]", "ARC-Easy",
        "points vs fp32 [95% CI]",
    ]  # fmt: skip
    note = (
        f"\n{data['windows']} windows of {data['window_tokens']} WikiText-2 tokens and "
        f"{data['questions']} questions, paired bootstrap.\n\n"
    )
    return table(header, rows) + note + conditions(list(data["schemes"].values()))


def sweep() -> str:
    runs = load("sweep")["runs"]
    groups = grouped(runs, "rate", "policy")
    rows = [
        [f"{rate:g}", policy, *latency(groups[rate, policy])]
        for rate in sorted({run["rate"] for run in runs})
        for policy in ("sequential", "static", "continuous")
        if (rate, policy) in groups
    ]
    return table(["req/s", "policy", *LATENCY_HEADER], rows) + repeats(groups) + conditions(runs)


def ablation(name: str) -> str:
    data = load(name)
    groups = grouped(data["runs"], "variant")
    rows = [
        [
            variant,
            *latency(group),
            column(group, "cached_prompt_fraction", 0, 100) + "%",
            column(group, "preemptions", 0),
        ]
        for (variant,), group in groups.items()
    ]
    header = ["variant", *LATENCY_HEADER, "prompt tokens from cache", "preemptions"]
    return table(header, rows) + repeats(groups) + conditions(data["runs"])


def offline() -> str:
    data = load("offline")
    groups = grouped(data["runs"], "case")
    rows = [
        [
            case.partition("/")[2],
            column(group, "tokens_per_second", 1),
            column(group, "acceptance", 0, 100) + "%" if "acceptance" in group[0] else "",
        ]
        for (case,), group in groups.items()
    ]
    header = ["case", "tokens/s", "draft tokens accepted"]
    return table(header, rows) + repeats(groups) + conditions(data["runs"])


def llamacpp() -> str:
    data = load("llamacpp")
    groups = grouped(data["runs"], "server")
    rows = [[name, *latency(group)] for (name,), group in groups.items()]
    note = f"\nllama.cpp {data['llama_cpp']}, {data['rate']:g} requests per second.\n"
    if not any(name.startswith("llama.cpp") for (name,) in groups):
        dropped: list[Run] = json.loads((RESULTS / "dropped.json").read_text(encoding="utf-8"))
        for run in dropped:
            if run["file"] == "llamacpp":
                note += (
                    f"\nNo valid llama.cpp row: its run ({run['server']}) was dropped because other"
                    f" programs used {run['cpu_other_median']:.0f}% of the CPU. Even so it reached"
                    f" {run['tokens_per_second']:.1f} tokens/s.\n"
                )
    return (
        table(["server", *LATENCY_HEADER], rows) + note + repeats(groups) + conditions(data["runs"])
    )


SECTIONS = [
    ("parity", "Same tokens as transformers", parity),
    ("sweep", "Batching policy against request rate", sweep),
    ("quality", "Precision", quality),
    ("prefix", "Prefix cache: 512 shared tokens before every prompt", lambda: ablation("prefix")),
    ("memory", "Running out of KV blocks", lambda: ablation("memory")),
    ("chunk", "Token budget per iteration, long prompts", lambda: ablation("chunk")),
    ("offline", "Offline throughput, speculation, LoRA", offline),
    ("llamacpp", "llama.cpp under the same load", llamacpp),
]


def main() -> None:
    parts = [
        "# Results\n",
        "Generated by `python bench/tables.py` from the files in `results/`. Values are the median"
        " of the repeats, with the smallest and largest in brackets. TTFT is the time to the first"
        " token, counted from the planned arrival; ITL is the gap between streamed tokens.\n",
    ]
    for name, title, render in SECTIONS:
        if (RESULTS / f"{name}.json").exists():
            environment = load(name)["environment"]
            parts.append(f"## {title}\n\n{render()}")
            parts.append(
                f"`results/{name}.json`, {environment['date']}, commit {environment['commit']}, "
                f"{environment.get('gpu', 'CPU')}, torch {environment['torch']}\n"
            )
    (ROOT / "docs" / "results.md").write_text("\n".join(parts), encoding="utf-8", newline="\n")
    print("wrote docs/results.md")


if __name__ == "__main__":
    main()
