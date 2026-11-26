"""Compare eval runs side by side, and flag cases that got worse.

Reads results/<run>.json files written by `agentscope eval`. Nothing here calls a model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCORE_KEYS = (
    "category_correct",
    "root_cause_correct",
    "rollback_correct",
    "checked_deploys",
    "checked_logs",
    "explanation_grounded",
)


def load_run(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("model", "unknown")
    data["path"] = str(path)
    return data


def run_title(run: dict[str, Any]) -> str:
    return f"{run['run_name']} ({run['model']}, prompt {run['prompt_version']})"


def summary_table(runs: list[dict[str, Any]]) -> str:
    """Markdown table: one row per score, one column per run."""
    header = "| Score | " + " | ".join(r["run_name"] for r in runs) + " |"
    rule = "|---|" + "---:|" * len(runs)
    lines = [header, rule]
    for key in SCORE_KEYS:
        cells = [_fmt(r["summary"].get(key)) for r in runs]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines.append(
        "| latency p50 (s) | "
        + " | ".join(_fmt(r["summary"].get("latency_p50_s")) for r in runs)
        + " |"
    )
    lines.append("| cases | " + " | ".join(str(r["summary"].get("n", "?")) for r in runs) + " |")
    return "\n".join(lines)


def regressions(base: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Cases where `new` scores lower than `base`, matched by alert text."""
    base_rows = {row["alert"]: row for row in base["rows"]}
    out: list[str] = []
    for row in new["rows"]:
        before = base_rows.get(row["alert"])
        if before is None:
            continue
        old_scores = {s["key"]: s["score"] for s in before["scores"]}
        for s in row["scores"]:
            was = old_scores.get(s["key"])
            if was is not None and s["score"] < was:
                out.append(f"{row['alert'][:60]} | {s['key']} {was:g} -> {s['score']:g}")
    return out


def render(runs: list[dict[str, Any]]) -> str:
    parts = ["## Run summary", "", summary_table(runs), "", "## Runs", ""]
    parts += [f"- {run_title(r)}; judge: {r.get('judge') or 'none'}" for r in runs]
    if len(runs) >= 2:
        base = runs[0]
        for other in runs[1:]:
            regs = regressions(base, other)
            parts += ["", f"## Worse than {base['run_name']}: {other['run_name']}", ""]
            parts += [f"- {r}" for r in regs] if regs else ["- none"]
    return "\n".join(parts)


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"
