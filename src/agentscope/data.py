"""Loads the fake production data: logs, deploys, runbooks and eval cases."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentscope.config import DATA_DIR


@dataclass(frozen=True)
class RunbookChunk:
    source: str
    text: str


@dataclass(frozen=True)
class Dataset:
    logs: dict[str, list[str]]
    deploys: dict[str, list[dict[str, str]]]
    runbook_chunks: tuple[RunbookChunk, ...]


def _load_json(path: Path) -> object:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=4)
def load_dataset(data_dir: Path = DATA_DIR) -> Dataset:
    logs = _load_json(data_dir / "logs.json")
    deploys = _load_json(data_dir / "deploys.json")
    if not isinstance(logs, dict) or not isinstance(deploys, dict):
        raise ValueError("logs.json and deploys.json must be JSON objects")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks: list[RunbookChunk] = []
    for md in sorted((data_dir / "runbooks").glob("*.md")):
        for piece in splitter.split_text(md.read_text(encoding="utf-8")):
            chunks.append(RunbookChunk(source=md.name, text=piece))

    return Dataset(
        logs={str(k): [str(line) for line in v] for k, v in logs.items()},
        deploys={str(k): list(v) for k, v in deploys.items()},
        runbook_chunks=tuple(chunks),
    )


SPLITS = ("dev", "heldout")


def load_eval_cases(path: Path | None = None, split: str | None = None) -> list[dict[str, object]]:
    """Load the labelled cases. split="dev" or "heldout" keeps only that split; None keeps all.

    Prompts are tuned on dev only. Heldout is run to report a number that tuning cannot have
    leaked into.
    """
    target = path or DATA_DIR / "eval_cases.json"
    data = _load_json(target)
    if not isinstance(data, list):
        raise ValueError(f"{target} must be a JSON list")
    if split is None:
        return data
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    return [c for c in data if c.get("split") == split]
