"""Start and stop a server process for a measurement."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import psutil

from common import MODEL, ROOT


@dataclass(frozen=True)
class Server:
    port: int
    pid: int

    def metrics(self) -> dict[str, float]:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics", timeout=30) as reply:
            lines = reply.read().decode().splitlines()
        return {
            name: float(value)
            for name, value in (line.rsplit(" ", 1) for line in lines if not line.startswith("#"))
        }


@contextmanager
def interleave_server(*options: str, port: int = 8011) -> Iterator[Server]:
    command = [sys.executable, "-m", "interleave.cli", "serve", str(MODEL), "--name", "qwen"]
    with running([*command, "--port", str(port), *options], port, "interleave") as server:
        yield server


@contextmanager
def running(command: list[str], port: int, name: str) -> Iterator[Server]:
    log = (ROOT / "results" / f"{name}-server.log").open("w", encoding="utf-8")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        _wait_until_healthy(process, port, log.name)
        prioritize(process.pid)
        yield Server(port, process.pid)
    finally:
        process.terminate()
        process.wait(timeout=30)
        log.close()


def prioritize(pid: int | None = None) -> None:
    """Move a process one priority class up.

    The laptop these numbers come from was rendering video at the same time. At equal priority the
    server mostly measured how the operating system shares four busy cores.
    """
    process = psutil.Process(pid)
    for p in (process, *process.children(recursive=True)):
        p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0)


def _wait_until_healthy(process: subprocess.Popen[bytes], port: int, log: str) -> None:
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with code {process.returncode}, see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.5)
    raise RuntimeError(f"server did not become healthy, see {log}")
