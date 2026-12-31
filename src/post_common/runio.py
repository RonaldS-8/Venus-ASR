"""Manifest/result I/O shared by all model runners (standard library only).

Each runner lives in its own virtualenv and imports only this module from
``name_bench``, so it must not depend on third-party packages.

Manifest line: ``{"uttid", "wav", "text", "duration"}``.
Result line: ``{"uttid", "text", "decode_s", "audio_s"}`` plus optional
``"partials": [[time_s, text], ...]``, ``"final_time_s"`` for streaming runs
and ``"nbest": [text, ...]``.

Hotwords come either from ``--hotwords`` (one global list, one per line) or
from ``--hotword-lists`` (per-utterance JSONL ``{"uttid", "hotwords"}``).
"""

import argparse
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Item:
    """One manifest entry."""

    uttid: str
    wav: str
    text: str
    duration: float


@dataclass
class Result:
    """One decoded utterance."""

    uttid: str
    text: str
    decode_s: float
    audio_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        record = {
            "uttid": self.uttid,
            "text": self.text,
            "decode_s": round(self.decode_s, 6),
            "audio_s": round(self.audio_s, 6),
            **self.extra,
        }
        return json.dumps(record, ensure_ascii=False)


def read_manifest(path: Path, limit: int | None = None) -> list[Item]:
    """Read a JSONL manifest; ``limit`` keeps the first N lines."""
    items: list[Item] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            items.append(Item(d["uttid"], d["wav"], d["text"], float(d["duration"])))
            if limit is not None and len(items) >= limit:
                break
    if not items:
        raise ValueError(f"manifest {path} is empty")
    return items


def read_hotwords(path: Path | None) -> list[str]:
    """One hotword per line; ``None`` means the no-hotword condition."""
    if path is None:
        return []
    words = [w.strip() for w in path.read_text(encoding="utf-8").splitlines()]
    words = [w for w in words if w]
    if not words:
        raise ValueError(f"hotword file {path} is empty")
    return words


class Hotwords:
    """The hotword condition of a run: none, one global list or per utterance.

    ``for_utt`` raises when a per-utterance run meets an uttid without a list
    or with an empty list, so a missing list never silently decodes unbiased.
    """

    def __init__(self, path: Path | None = None, lists: Path | None = None) -> None:
        if path is not None and lists is not None:
            raise ValueError("--hotwords and --hotword-lists are exclusive")
        self.global_words = read_hotwords(path)
        self.lists = read_hotword_lists(lists) if lists is not None else None

    @property
    def active(self) -> bool:
        return bool(self.global_words) or self.lists is not None

    def for_utt(self, uttid: str) -> list[str]:
        if self.lists is None:
            return self.global_words
        if uttid not in self.lists:
            raise KeyError(f"no hotword list for {uttid}")
        return self.lists[uttid]

    def check(self, items: list[Item]) -> None:
        """Fail before decoding if any manifest uttid has no list."""
        if self.lists is None:
            return
        missing = [i.uttid for i in items if i.uttid not in self.lists]
        if missing:
            raise KeyError(f"{len(missing)} uttids have no list, e.g. {missing[0]}")


def read_hotword_lists(path: Path) -> dict[str, list[str]]:
    """Per-utterance lists; duplicate uttids and an empty file raise.

    An empty list is allowed: retrieval found nothing close enough, so the
    utterance is decoded without hotwords.
    """
    out: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            words = [w.strip() for w in d["hotwords"] if w.strip()]
            if d["uttid"] in out:
                raise ValueError(f"duplicate uttid {d['uttid']} in {path}")
            out[d["uttid"]] = words
    if not out:
        raise ValueError(f"hotword list file {path} is empty")
    return out


def read_results(path: Path) -> dict[str, dict[str, Any]]:
    """Results keyed by uttid; duplicate ids raise."""
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d["uttid"] in out:
                raise ValueError(f"duplicate uttid {d['uttid']} in {path}")
            out[d["uttid"]] = d
    return out


class ResultWriter:
    """Append results and skip uttids already present (resumable runs)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set(read_results(path)) if path.exists() else set()

    def pending(self, items: list[Item]) -> Iterator[Item]:
        return (item for item in items if item.uttid not in self.done)

    def write(self, result: Result) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(result.to_json() + "\n")
        self.done.add(result.uttid)


def runner_args(description: str) -> argparse.ArgumentParser:
    """Arguments every runner accepts."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hotwords", type=Path, default=None)
    p.add_argument("--hotword-lists", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--threads", type=int, default=8)
    return p


class Stopwatch:
    """Wall-clock timer for one decode call."""

    def __enter__(self) -> "Stopwatch":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self.start


class StreamClock:
    """Simulated real-time feed: audio chunk ``k`` arrives at its end time.

    Processing of a chunk starts when both the chunk has arrived and the
    previous chunk is done; emission time is start + measured compute.
    """

    def __init__(self) -> None:
        self.now = 0.0

    def process(self, arrival_s: float, compute_s: float) -> float:
        self.now = max(self.now, arrival_s) + compute_s
        return self.now
