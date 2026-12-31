import json
from pathlib import Path

import pytest

from asr_side.voice_gate import longest_speech


def _speech(probs: list[float], **kw: float) -> float:
    args = {"hop_s": 0.1, "enter": 0.5, "leave": 0.35, "min_silence": 0.2} | kw
    return round(longest_speech(probs, **args), 6)


def test_longest_speech_uses_two_thresholds() -> None:
    assert _speech([]) == 0
    assert _speech([0.4, 0.4]) == 0  # above leave, but never entered
    assert _speech([0.5, 0.4, 0.4, 0.1]) == 0.3
    # one quiet frame does not end the stretch, two do
    assert _speech([0.9, 0.1, 0.9]) == 0.3
    assert _speech([0.9, 0.1, 0.1, 0.9]) == 0.1


@pytest.mark.parametrize("kw", [{"hop_s": 0}, {"leave": 0.6}, {"enter": 1.2}])
def test_longest_speech_rejects_bad_settings(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        _speech([0.9], **kw)


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)
