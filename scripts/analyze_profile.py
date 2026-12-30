"""Summarize GGA JSONL request metrics offline; standard library only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean


def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def summarize(path):
    groups = defaultdict(list)
    malformed = 0
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected object")
            except ValueError:
                malformed += 1
                continue
            groups[(str(row.get("role", "unknown")),
                    str(row.get("variant", "unknown")))].append(row)
    result = {"malformed_lines": malformed, "groups": []}
    for (role, variant), rows in sorted(groups.items()):
        successful = [r for r in rows if r.get("status") == "ok"]
        metrics = defaultdict(list)
        for row in successful:
            for key, value in row.items():
                if key.endswith("_ms") and type(value) in (int, float) and math.isfinite(value):
                    metrics[key].append(value)
        result["groups"].append({
            "role": role, "variant": variant, "requests": len(rows),
            "successful": len(successful), "other_status": len(rows)-len(successful),
            "metrics": {key: {"n": len(v), "mean": mean(v),
                              "p50": percentile(v, .50), "p95": percentile(v, .95),
                              "p99": percentile(v, .99)}
                        for key, v in sorted(metrics.items())}
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize(args.log), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
