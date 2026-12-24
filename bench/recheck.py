"""Throw out runs that were measured while other programs kept the CPU busy.

The benchmark scripts skip runs that are already in their result file, so running one again after
this repeats exactly the runs that were dropped. The rule looks at the load only, never at the
measured result. Dropped runs are listed in results/dropped.json.
"""

from __future__ import annotations

import json

from common import RESULTS

LIMIT = 45  # percent, median over the run


def main() -> None:
    log = RESULTS / "dropped.json"
    dropped = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    for name in ("sweep", "prefix", "memory", "chunk", "offline", "llamacpp"):
        path = RESULTS / f"{name}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        kept = []
        for run in payload["runs"]:
            load = run["machine"]["cpu_other"]["median"]
            if load <= LIMIT:
                kept.append(run)
                continue
            keys = ("policy", "rate", "variant", "server", "case", "repeat", "tokens_per_second")
            entry = {
                "file": name,
                "cpu_other_median": load,
                **{k: run[k] for k in keys if k in run},
            }
            dropped.append(entry)
            print("dropped", entry)
        payload["runs"] = kept
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    log.write_text(json.dumps(dropped, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
