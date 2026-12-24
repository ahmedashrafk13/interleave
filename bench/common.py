"""Shared by all measurement scripts: where files go, and what the machine was doing."""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "models" / "data"
MODEL = ROOT / "models" / "qwen2.5-0.5b-instruct"

_FIELDS = "temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used"


@dataclass
class Monitor:
    """Samples GPU and CPU state once a second while a measurement runs.

    `cpu_other` is the load from processes that do not belong to the measurement. The numbers in
    this repo were taken on a laptop that was in use, so it matters.
    """

    own_pids: list[int] = field(default_factory=lambda: [os.getpid()])
    samples: list[dict[str, float]] = field(default_factory=list)

    def __enter__(self) -> Monitor:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        own: list[psutil.Process] = []
        for pid in self.own_pids:
            try:
                process = psutil.Process(pid)
                own += [process, *process.children(recursive=True)]
            except psutil.NoSuchProcess:
                continue
        for process in own:
            _cpu(process)
        psutil.cpu_percent()
        cores = psutil.cpu_count() or 1
        while not self._stop.wait(1.0):
            total = psutil.cpu_percent()
            mine = sum(_cpu(p) for p in own) / cores
            sample = {"cpu_total": total, "cpu_other": max(0.0, total - mine)}
            query = ["nvidia-smi", f"--query-gpu={_FIELDS}", "--format=csv,noheader,nounits"]
            reply = subprocess.run(query, capture_output=True, text=True, check=False)
            values = reply.stdout.strip().split(", ")
            if reply.returncode == 0 and len(values) == 5:
                names = ("gpu_temp_c", "gpu_clock_mhz", "gpu_power_w", "gpu_util", "gpu_mem_mb")
                for name, value in zip(names, values, strict=True):
                    try:
                        sample[name] = float(value)
                    except ValueError:
                        continue
            self.samples.append(sample)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for key in sorted({k for s in self.samples for k in s}):
            values = [s[key] for s in self.samples if key in s]
            out[key] = {
                "min": round(min(values), 1),
                "median": round(statistics.median(values), 1),
                "max": round(max(values), 1),
            }
        return out


def _cpu(process: psutil.Process) -> float:
    try:
        return float(process.cpu_percent())
    except psutil.Error:
        return 0.0


def environment() -> dict[str, Any]:
    import torch

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit.stdout.strip(),
        "os": platform.platform(terse=True),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    return out


def peak_gpu_mb() -> float:
    """Most GPU memory this process has reserved since the last call."""
    import torch

    peak = torch.cuda.max_memory_reserved() / 1e6
    torch.cuda.reset_peak_memory_stats()
    return round(peak, 1)


def save(name: str, payload: dict[str, Any]) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(ROOT)}")


def load_runs(name: str) -> list[dict[str, Any]]:
    """Runs saved by an earlier, interrupted invocation, so that it can be continued."""
    path = RESULTS / f"{name}.json"
    if not path.exists():
        return []
    runs: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))["runs"]
    return runs


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between order statistics, as numpy does by default."""
    ordered = sorted(values)
    at = (len(ordered) - 1) * q / 100
    low = int(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)
