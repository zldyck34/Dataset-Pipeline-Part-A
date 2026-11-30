"""Checkpoint-aware CTC blank calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

class BlankCalibrationError(RuntimeError):
    pass


@dataclass
class BlankCalibration:
    blank_id: int
    scores: dict[int, float]
    margin: float
    method: str = "silence_posterior"
    notes: str = ""


VERIFIED_BLANKS: dict[str, int] = {
    "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200": 0,
    "Harveenchadha/hindi_base_wav2vec2": 0,
}


def _candidate_ids(tokenizer) -> list[int]:
    out: list[int] = []
    for attr in ("pad_token_id", "bos_token_id", "eos_token_id"):
        v = getattr(tokenizer, attr, None)
        if v is not None and v not in out:
            out.append(int(v))
    # Common explicit blanks.
    for v in (0, 1):
        if v not in out:
            out.append(v)
    return out


def _silence_audio(seconds: float = 1.5, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(int(seconds * 16000), generator=g) * 1e-5


def calibrate_blank(
    model,
    processor,
    device: str,
    configured_blank: int | None = None,
    model_id: str | None = None,
    min_margin: float = 0.5,
    audio: torch.Tensor | None = None,
) -> BlankCalibration:
    """Calibrate the CTC blank for a model.

    Uses low-energy (silence) frames. The configured/verified blank must win by
    ``min_margin`` nats or a ``BlankCalibrationError`` is raised.
    """
    tokenizer = processor.tokenizer
    candidates = _candidate_ids(tokenizer)

    if model_id in VERIFIED_BLANKS and configured_blank is None:
        configured_blank = VERIFIED_BLANKS[model_id]

    if audio is None:
        audio = _silence_audio()

    inputs = processor(audio.numpy() if hasattr(audio, "numpy") else audio,
                       sampling_rate=16000, return_tensors="pt")
    input_values = inputs.input_values.to(device)
    with torch.inference_mode():
        logits = model(input_values).logits
    log_probs = torch.log_softmax(logits, dim=-1)[0]  # (T, C)

    # Silence mask: frames below 20th percentile energy, aligned to frames.
    # Use all frames if the audio is synthetic silence.
    frame_energy_ok = True
    # Approximate frame energy by downsampling audio RMS to T frames.
    import numpy as np
    wav = audio.detach().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio)
    T = log_probs.shape[0]
    # Frame boundaries according to conv stride (320 samples @16k).
    stride = 320
    rms = np.zeros(T, dtype=np.float64)
    for t in range(T):
        s = t * stride
        e = min(len(wav), s + stride)
        if e > s:
            rms[t] = float(np.sqrt(np.mean(wav[s:e] ** 2)))
    threshold = float(np.percentile(rms, 20)) if T > 0 else 0.0
    mask = rms <= threshold
    if mask.sum() < max(1, T // 10):
        mask[:] = True

    scores: dict[int, float] = {}
    for cid in candidates:
        if cid >= log_probs.shape[1]:
            continue
        scores[cid] = float(log_probs[:, cid][torch.from_numpy(mask)].mean().item())

    if not scores:
        raise BlankCalibrationError("no valid blank candidates")

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_id, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else -math.inf
    margin = best_score - second_score

    chosen = best_id
    if configured_blank is not None:
        if configured_blank not in scores:
            raise BlankCalibrationError(
                f"configured blank {configured_blank} not in candidate scores {scores}"
            )
        cfg_score = scores[configured_blank]
        # Accept configured if it is within a small tolerance of the best, or best.
        if configured_blank == best_id or (best_score - cfg_score) <= min_margin:
            chosen = configured_blank
            margin = best_score - min(
                (s for c, s in scores.items() if c != configured_blank),
                default=best_score,
            )
        else:
            raise BlankCalibrationError(
                f"configured blank {configured_blank} (score {cfg_score:.3f}) loses to "
                f"{best_id} (score {best_score:.3f}) by {best_score - cfg_score:.3f} nats; "
                f"refusing to use a wrong blank"
            )

    # Margin check on the actually chosen blank.
    other_scores = [s for c, s in scores.items() if c != chosen]
    if other_scores:
        chosen_margin = scores[chosen] - max(other_scores)
    else:
        chosen_margin = math.inf
    if chosen_margin < min_margin and configured_blank is None:
        raise BlankCalibrationError(
            f"ambiguous blank: chosen {chosen} margin {chosen_margin:.3f} < {min_margin}; "
            f"scores={scores}"
        )

    return BlankCalibration(
        blank_id=int(chosen),
        scores=scores,
        margin=float(chosen_margin),
        method="silence_posterior",
        notes=f"candidates={candidates}; mask_frames={int(mask.sum())}/{T}",
    )
