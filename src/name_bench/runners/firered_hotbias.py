"""M8: FireRedASR2-AED with the HotBias FireRed adapter (CPU or CUDA, offline).

Decoding follows HotBias ``firered_asr2_aed/infer.py``: greedy beam 1,
softmax smoothing 1.25, no external LM. ``nohot`` is the unmodified greedy
baseline; ``hot`` adds the aligned Top-50 gated fusion. HotBias keeps only
the first ``max_candidates`` names (default 40 upstream); here the cap is set
to the full list size and any dropped name is an error, so every model sees
the same list.

``--lang-gate`` (E3 P2, plan 6h): at a decoding step whose unbiased top-1
token is an English BPE piece, the bias on Han-character tokens is zeroed,
so a Chinese hotword cannot overwrite English speech; English hotwords keep
their bias. Implemented by wrapping HotBias ``gated_fusion_output``.

``--bias-scale`` and ``--rank-gate`` (T6 diagnosis 2026-12-18): HotBias
caps its per-token bias at 10 and only biases tokens in the raw top-50; some
name tokens lose to a common-word homophone by up to 12.5 logits, and rare
name characters can rank beyond 1,000. ``--bias-scale`` multiplies the
gated bias, ``--rank-gate`` widens the top-K gate.

``--homophone-gate`` (2026-12-18): besides the raw top-K, a candidate
token also passes the gate when it is a Han character sharing a toned
pinyin reading (any heteronym) with the step's raw top-1 token, so a rare
name character that is acoustically identical to the top-1 (澍 vs 述) is
not excluded by its low language-model rank.

``--gain-threshold`` (2026-12-18): HotBias biases a candidate by
``clamp(gain * (gap + 0.3), 0, 10)``. On T6 the adapter's gain separates
name sentences (median 1.32) from common-word sentences (median 0.47), but a
gain below 1 or a gap over 9.7 never overtakes. For gated candidates with
``gain >= threshold`` that are Han-character tokens the bias is raised to
the full required overtake (``gap + 0.3``), without the cap of 10; English
candidates and all others are unchanged (on T5 the rule over-pushed
English near forms such as electric -> electronic).

Instrumentation (user decision 2026-12-17): when the gate changes a step's
output (the biased argmax was a Han token and the gated argmax is not), the
result records ``lang_gate_events``: the unbiased top-1, the blocked Han
token and the emitted token. These are the cases to review if a Chinese
name first heard as English is kept English.
"""

import re
import sys
from pathlib import Path

import torch

from post_common.runio import (
    Hotwords,
    Result,
    ResultWriter,
    Stopwatch,
    read_manifest,
    runner_args,
)


def load_fusion(checkpoint: Path, bridge: object) -> torch.nn.Module:
    """Load a completed FireRed adapter, as upstream ``infer.py`` does."""
    from hotbias import AttentionFusionConfig, FrozenFeatureAttentionFusion

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("initialization_only", False) or not payload.get(
        "alignment_completed", False
    ):
        raise ValueError(f"{checkpoint} is not a completed FireRed adapter")
    fusion = FrozenFeatureAttentionFusion(AttentionFusionConfig(**payload["config"]))
    fusion.load_state_dict(payload["model_state"], strict=True)
    text_dim = bridge.model.decoder.tgt_word_emb.embedding_dim  # type: ignore[attr-defined]
    if fusion.config.audio_dim != 1280 or fusion.config.text_dim != text_dim:
        raise ValueError("FireRed adapter and ASR dimensions do not match")
    device = bridge.device  # type: ignore[attr-defined]
    return fusion.to(device=device, dtype=torch.float32).eval()


HAN = re.compile(r"[\u3400-\u9fff]")
EN_PIECE = re.compile(r"^\u2581?[A-Za-z']+$")


def token_masks(
    id2word: list[str], device: object
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boolean vocab masks: English BPE pieces, Han-character tokens."""
    en = torch.tensor([bool(EN_PIECE.match(w)) for w in id2word], device=device)
    han = torch.tensor([bool(HAN.search(w)) for w in id2word], device=device)
    if not en.any() or not han.any():
        raise ValueError("vocabulary has no English or no Han tokens")
    return en, han


def han_readings(id2word: list[str]) -> dict[int, frozenset[str]]:
    """Toned pinyin readings (all heteronyms) of single-Han-character tokens."""
    from pypinyin import Style, pinyin

    out: dict[int, frozenset[str]] = {}
    for i, w in enumerate(id2word):
        if len(w) == 1 and HAN.match(w):
            out[i] = frozenset(
                pinyin(
                    w, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True
                )[0]
            )
    if not out:
        raise ValueError("vocabulary has no Han tokens")
    return out


def install_homophone_gate(infer_module: object, bridge: object) -> dict:
    """Wrap ``build_online_sample``: open the gate for top-1 homophones."""
    readings = han_readings(bridge.tokenizer.dict.id2word)  # type: ignore[attr-defined]
    original = infer_module.build_online_sample  # type: ignore[attr-defined]
    state = {"opened": 0}

    def built(*args: object, **kwargs: object) -> dict:
        sample = original(*args, **kwargs)
        top = int(sample["base_logits"][0].argmax())
        top_r = readings.get(top)
        if not top_r:
            return sample
        ids = sample["candidate_token_ids"][0].tolist()
        gate = sample["candidate_gate_mask"].clone()
        for j, tid in enumerate(ids):
            if not bool(gate[0, j]) and readings.get(tid, frozenset()) & top_r:
                gate[0, j] = True
                state["opened"] += 1
        sample["candidate_gate_mask"] = gate
        return sample

    infer_module.build_online_sample = built  # type: ignore[attr-defined]
    return state


def install_gain_threshold(
    infer_module: object, threshold: float, bridge: object
) -> dict:
    """Raise confident Han candidates (gain >= threshold) to a full overtake."""
    if not 0 < threshold:
        raise ValueError("gain threshold must be positive")
    words = bridge.tokenizer.dict.id2word  # type: ignore[attr-defined]
    _, han = token_masks(words, bridge.device)  # type: ignore[attr-defined]
    original = infer_module.gated_fusion_output  # type: ignore[attr-defined]
    state = {"raised": 0}

    def raised(fusion: object, sample: dict) -> dict:
        out = original(fusion, sample)
        bias = out["candidate_bias"]
        confident = (
            out["candidate_gate_mask"]
            & (out["gain"].float() >= threshold)
            & han[sample["candidate_token_ids"]]
        )
        new = torch.where(
            confident, torch.maximum(bias, out["required_bias"].float()), bias
        )
        if not bool((new != bias).any()):
            return out
        state["raised"] += int((new != bias).sum())
        base = sample["base_logits"]
        delta = torch.zeros_like(base).scatter_reduce(
            1, sample["candidate_token_ids"], new.to(base.dtype),
            reduce="amax", include_self=True,
        )  # fmt: skip
        return {
            **out,
            "candidate_bias": new,
            "delta_logits": delta,
            "final_logits": base + delta,
        }

    infer_module.gated_fusion_output = raised  # type: ignore[attr-defined]
    return state


def install_bias_scale(infer_module: object, scale: float) -> None:
    """Multiply the gated HotBias bias by ``scale`` (wraps the fusion)."""
    if scale <= 0:
        raise ValueError("bias scale must be positive")
    original = infer_module.gated_fusion_output  # type: ignore[attr-defined]

    def scaled(fusion: object, sample: dict) -> dict:
        out = original(fusion, sample)
        delta = out["delta_logits"] * scale
        return {
            **out,
            "delta_logits": delta,
            "final_logits": sample["base_logits"] + delta,
        }

    infer_module.gated_fusion_output = scaled  # type: ignore[attr-defined]


def install_lang_gate(infer_module: object, bridge: object) -> dict:
    """Wrap ``gated_fusion_output`` in ``infer_module``.

    Returns live state: ``gated_steps`` (steps whose Han bias was removed)
    and ``events`` (steps whose output the gate changed).
    """
    words = bridge.tokenizer.dict.id2word  # type: ignore[attr-defined]
    en, han = token_masks(words, bridge.device)  # type: ignore[attr-defined]
    original = infer_module.gated_fusion_output  # type: ignore[attr-defined]
    state: dict = {"gated_steps": 0, "events": []}

    def gated(fusion: object, sample: dict) -> dict:
        out = original(fusion, sample)
        base = sample["base_logits"]
        top = int(base[0].argmax())
        if bool(en[top]):
            delta = out["delta_logits"].masked_fill(han[None, :], 0.0)
            if bool((delta != out["delta_logits"]).any()):
                state["gated_steps"] += 1
                was = int(out["final_logits"][0].argmax())
                now = int((base + delta)[0].argmax())
                if was != now:
                    state["events"].append(
                        {
                            "top1": words[top],
                            "blocked": words[was],
                            "emitted": words[now],
                        }
                    )
            out = {**out, "delta_logits": delta, "final_logits": base + delta}
        return out

    infer_module.gated_fusion_output = gated  # type: ignore[attr-defined]
    return state


def main(argv: list[str] | None = None) -> None:
    p = runner_args(__doc__ or "")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--firered-repo", type=Path, required=True)
    p.add_argument("--hotbias-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--device", default="cpu", help="cpu or cuda[:N]")
    p.add_argument("--bias-scale", type=float, default=1.0)
    p.add_argument("--rank-gate", type=int, default=50)
    p.add_argument(
        "--gain-threshold",
        type=float,
        default=None,
        help="full overtake for candidates whose HotBias gain >= this",
    )
    p.add_argument(
        "--homophone-gate",
        action="store_true",
        help="also gate in candidates homophonous with the raw top-1 token",
    )
    p.add_argument(
        "--lang-gate",
        action="store_true",
        help="E3 P2: no Han-token bias where the unbiased top-1 is English",
    )
    args = p.parse_args(argv)

    sys.path.insert(0, str(args.hotbias_dir))
    import firered_asr2_aed.infer as infer_module
    from firered_asr2_aed.features import load_bridge
    from firered_asr2_aed.infer import decode

    torch.set_num_threads(args.threads)
    hotwords = Hotwords(args.hotwords, args.hotword_lists)
    bridge = load_bridge(str(args.model_dir), str(args.firered_repo), args.device)
    fusion = load_fusion(args.checkpoint, bridge) if hotwords.active else None
    homo = install_homophone_gate(infer_module, bridge) if args.homophone_gate else None
    raise_state = (
        install_gain_threshold(infer_module, args.gain_threshold, bridge)
        if args.gain_threshold is not None
        else None
    )
    if args.bias_scale != 1.0:
        install_bias_scale(infer_module, args.bias_scale)
    gate = install_lang_gate(infer_module, bridge) if args.lang_gate else None
    writer = ResultWriter(args.out)
    items = read_manifest(args.manifest, args.limit)
    hotwords.check(items)
    for item in writer.pending(items):
        words = hotwords.for_utt(item.uttid)
        gated_before = gate["gated_steps"] if gate is not None else 0
        if gate is not None:
            gate["events"] = []
        opened_before = homo["opened"] if homo is not None else 0
        raised_before = raise_state["raised"] if raise_state is not None else 0
        with Stopwatch() as sw, torch.inference_mode():
            encoded = bridge.encode(item.wav)
            if fusion is None or not words:
                out = decode(bridge, encoded, max_tokens=args.max_tokens)
            else:
                out = decode(
                    bridge,
                    encoded,
                    hotwords=words,
                    fusion=fusion,
                    max_candidates=len(words),
                    max_tokens=args.max_tokens,
                    rank_gate=args.rank_gate,
                )
        if out["truncated"]:
            raise RuntimeError(f"{item.uttid}: hit --max-tokens {args.max_tokens}")
        stats = out["gate_statistics"]
        if stats["cap_dropped_hotwords"]:
            raise RuntimeError(f"{item.uttid}: HotBias dropped hotwords: {stats}")
        extra = (
            {k: stats[k] for k in ("kept_hotwords", "invalid_hotwords", "biased_steps")}
            if fusion is not None and words
            else {"kept_hotwords": 0} if fusion is not None else {}
        )
        if raise_state is not None:
            extra["gain_raised"] = raise_state["raised"] - raised_before
        if homo is not None:
            extra["homophone_gate_opened"] = homo["opened"] - opened_before
        if gate is not None:
            extra["lang_gated_steps"] = gate["gated_steps"] - gated_before
            extra["lang_gate_events"] = gate["events"]
        duration = float(encoded["duration_seconds"])
        writer.write(Result(item.uttid, out["text"], sw.elapsed, duration, extra))


if __name__ == "__main__":
    main(sys.argv[1:])
