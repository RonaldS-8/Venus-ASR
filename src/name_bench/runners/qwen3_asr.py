"""M6 / M7: Qwen3-ASR (transformers backend, CPU) with a context prompt.

The hotword list goes into ``context`` as one space-separated string, the
format used by the official transformers example. ``--hotword-lists`` gives
a list per utterance; ``--context-field`` (T6, 2026-12-18) prepends the
manifest field holding the previous sentence, as
``前文：<text>\n热词：<words>``.

Audio is read with soundfile and passed as a 16 kHz array (other rates
raise), so librosa is never needed; ``--device cuda`` runs on the GPU in
float32 like the CPU path.
"""

import json
import sys

import soundfile as sf
import torch
from qwen_asr import Qwen3ASRModel

from post_common.runio import (
    Hotwords,
    Result,
    ResultWriter,
    Stopwatch,
    read_manifest,
    runner_args,
)


def build_context(words: list[str], previous: str) -> str:
    """Context prompt: hotwords alone, or previous sentence plus hotwords."""
    hot = " ".join(words)
    if not previous:
        return hot
    return f"前文：{previous}\n热词：{hot}" if hot else f"前文：{previous}"


def cap_words(words: list[str], max_chars: int) -> list[str]:
    """Keep leading words while the space-joined string fits ``max_chars``.

    Mirrors the cloud rule that context is cut at 400 characters (12-21),
    but drops whole words so no hotword is cut in half. 0 means no cap.
    """
    if max_chars <= 0:
        return words
    kept: list[str] = []
    for word in words:
        if len(" ".join(kept + [word])) > max_chars:
            break
        kept.append(word)
    return kept


def main(argv: list[str] | None = None) -> None:
    p = runner_args(__doc__ or "")
    p.add_argument("--model", required=True, help="e.g. Qwen/Qwen3-ASR-0.6B")
    p.add_argument("--device", default="cpu", help="cpu or cuda[:N]")
    p.add_argument(
        "--context-field",
        help="manifest field with the previous sentence (e.g. context)",
    )
    p.add_argument(
        "--language",
        default="Chinese",
        help="language passed to the model; 'auto' lets it detect",
    )
    p.add_argument(
        "--max-context-chars",
        type=int,
        default=0,
        help="cap the hotword string (cloud context limit is 400); 0 = none",
    )
    args = p.parse_args(argv)
    language = None if args.language == "auto" else args.language

    torch.set_num_threads(args.threads)
    hotwords = Hotwords(args.hotwords, args.hotword_lists)
    previous: dict[str, str] = {}
    if args.context_field:
        for line in args.manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                previous[row["uttid"]] = row.get(args.context_field, "")
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.float32,
        device_map=args.device,
        max_inference_batch_size=1,
        max_new_tokens=256,
    )
    writer = ResultWriter(args.out)
    items = read_manifest(args.manifest, args.limit)
    hotwords.check(items)
    for item in writer.pending(items):
        context = build_context(
            cap_words(hotwords.for_utt(item.uttid), args.max_context_chars),
            previous.get(item.uttid, ""),
        )
        audio, sr = sf.read(item.wav, dtype="float32", always_2d=False)
        if sr != 16000:
            raise ValueError(f"{item.uttid}: expected 16 kHz audio, got {sr}")
        duration = len(audio) / sr
        with Stopwatch() as sw:
            res = model.transcribe(
                audio=[(audio, sr)], context=[context], language=[language]
            )
        writer.write(Result(item.uttid, res[0].text, sw.elapsed, duration))


if __name__ == "__main__":
    main(sys.argv[1:])
