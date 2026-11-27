"""Repeated runs: how much does a score move when nothing changes?

One eval run is one sample from a noisy process (sampling, tool order, provider load). Running
the same set N times and reporting mean, standard deviation and range tells you how big a
difference must be before it means anything. Nothing here calls a model.
"""

from __future__ import annotations

import statistics
from typing import Any

from agentscope.compare import SCORE_KEYS


def repeat_names(run_name: str, repeats: int) -> list[str]:
    return [f"{run_name}_r{i + 1}" for i in range(repeats)]


def aggregate(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/std/min/max per score across runs, plus cases whose outcome changed between runs."""
    if not reports:
        raise ValueError("no runs to aggregate")
    metrics: dict[str, dict[str, float]] = {}
    for key in SCORE_KEYS:
        values = [r["summary"][key] for r in reports if key in r["summary"]]
        if not values:
            continue
        metrics[key] = {
            "mean": round(statistics.fmean(values), 3),
            "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
        }
    return {
        "runs": [r["run_name"] for r in reports],
        "n_runs": len(reports),
        "n_cases": reports[0]["summary"].get("n", 0),
        "metrics": metrics,
        "unstable_cases": _unstable(reports),
    }


def _unstable(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cases where the same score was 1 in some runs and 0 in others."""
    seen: dict[tuple[str, str], list[float]] = {}
    for report in reports:
        for row in report["rows"]:
            for s in row["scores"]:
                seen.setdefault((row["alert"], s["key"]), []).append(float(s["score"]))
    out = [
        {"alert": alert, "score": key, "pass_rate": round(statistics.fmean(v), 2)}
        for (alert, key), v in seen.items()
        if 0.0 < statistics.fmean(v) < 1.0
    ]
    return sorted(out, key=lambda d: (d["pass_rate"], d["alert"]))


def render(agg: dict[str, Any]) -> str:
    lines = [
        f"{agg['n_runs']} runs of {agg['n_cases']} cases: {', '.join(agg['runs'])}",
        "",
        "| Score | mean | std | min | max |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, m in agg["metrics"].items():
        lines.append(f"| {key} | {m['mean']} | {m['std']} | {m['min']} | {m['max']} |")
    lines.append("")
    if agg["unstable_cases"]:
        lines.append("Cases whose result changed between identical runs:")
        for u in agg["unstable_cases"]:
            lines.append(f"- {u['alert'][:70]} | {u['score']} passed {u['pass_rate']:.0%} of runs")
    else:
        lines.append("No case changed result between runs.")
    return "\n".join(lines)
