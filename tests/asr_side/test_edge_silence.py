"""Only long silence at the two ends goes; everything between stays."""

import io
import json
import wave
from pathlib import Path

import pytest

from asr_side.edge_silence import cut_wav, keep_span, main

HOP = 0.1


def _span(shape: list[tuple[float, float]], **options: float) -> tuple[float, float]:
    """``shape`` is (probability, seconds) pieces."""
    probs = [p for p, s in shape for _ in range(round(s / HOP))]
    start, end = keep_span(probs, HOP, len(probs) * HOP, **options)
    return round(start, 3), round(end, 3)


def test_long_edges_are_cut_with_a_margin() -> None:
    assert _span([(0, 3), (0.9, 2), (0, 10)]) == (2.5, 5.5)


def test_short_edges_stay() -> None:
    assert _span([(0, 2.9), (0.9, 2), (0, 2.9)]) == (0, 7.8)


@pytest.mark.parametrize("pause", [0.5, 2, 5, 20])
def test_a_pause_is_never_cut(pause: float) -> None:
    whole = 4 + pause
    assert _span([(0.9, 2), (0, pause), (0.9, 2)]) == (0, whole)
    got = _span([(0, 3), (0.9, 2), (0, pause), (0.9, 2), (0, 10)])
    assert got == (2.5, 3 + whole + 0.5)


def test_faint_speech_after_a_pause_is_kept() -> None:
    assert _span([(0.9, 2), (0, 5), (0.15, 0.3), (0, 3)]) == (0, 7.8)


def test_no_sound_cuts_nothing() -> None:
    assert _span([(0.05, 8)]) == (0, 8)


def test_bad_options() -> None:
    with pytest.raises(ValueError, match="margin"):
        _span([(0.9, 1)], margin=2.0, min_edge=1.0)
    with pytest.raises(ValueError, match="positive"):
        keep_span([], HOP, 0)


def _wav(n: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, 1000, 0, "NONE", ""))
        f.writeframes(b"".join(i.to_bytes(2, "little") for i in range(n)))
    return out.getvalue()


def _samples(wav: bytes) -> list[int]:
    with wave.open(io.BytesIO(wav)) as f:
        raw = f.readframes(f.getnframes())
    return [int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)]


def test_cut_wav_copies_samples() -> None:
    assert _samples(cut_wav(_wav(3000), 1.0, 2.5)) == list(range(1000, 2500))
    assert _samples(cut_wav(_wav(3000), 0, 3.0)) == list(range(3000))
    with pytest.raises(ValueError, match="bad span"):
        cut_wav(_wav(100), 0, 1.0)


def test_command_line(tmp_path: Path) -> None:
    row = {"uttid": "a", "text": "", "decode_s": 0, "audio_s": 5.0, "hop_s": 0.1}
    row["probs"] = [0.9] * 10 + [0.0] * 40
    (tmp_path / "p").write_text(json.dumps(row) + "\n", encoding="utf-8")
    main(["--probs", str(tmp_path / "p"), "--out", str(tmp_path / "o")])
    out = json.loads((tmp_path / "o").read_text("utf-8"))
    assert (out["start_s"], out["end_s"], out["cut_s"]) == (0.0, 1.5, 3.5)
