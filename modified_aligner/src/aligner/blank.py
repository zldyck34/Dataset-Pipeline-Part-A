"""Checkpoint-aware CTC blank calibration.

The blank is chosen from the model's own posterior on silence frames, over the
full vocabulary. No assumption about ``pad_token_id`` or a fixed candidate list
is made, so this also works for other CTC checkpoints.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from dataclasses import dataclass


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


def _silence_audio(seconds: float = 1.5, seed: int = 0, sr: int = 16000) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(int(seconds * sr), generator=g) * 1e-5


def _frame_rms(wav: np.ndarray, n_frames: int) -> np.ndarray:
    """Per-model-frame RMS, using proportional frame boundaries.

    The old code hard-coded a 320-sample stride. That is wrong for any model
    with a different convolution stack.
    """
    rms = np.zeros(n_frames, dtype=np.float64)
    n = len(wav)
    if n == 0 or n_frames == 0:
        return rms
    for t in range(n_frames):
        s = int(round(t * n / n_frames))
        e = int(round((t + 1) * n / n_frames))
        if e > s:
            rms[t] = float(np.sqrt(np.mean(wav[s:e] ** 2)))
    return rms


def calibrate_blank(
    model,
    processor,
    device: str,
    configured_blank: int | None = None,
    model_id: str | None = None,
    min_margin: float = 0.5,
    audio: torch.Tensor | None = None,
) -> BlankCalibration:
    """Calibrate the CTC blank from silence-frame posteriors.

    The global best class is the candidate. A configured/verified blank is
    accepted only if it is the best class or within ``min_margin`` nats of it;
    otherwise a ``BlankCalibrationError`` is raised rather than silently using
    a wrong blank.
    """
    if model_id in VERIFIED_BLANKS and configured_blank is None:
        configured_blank = VERIFIED_BLANKS[model_id]

    if audio is None:
        audio = _silence_audio()
    wav = audio.detach().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio)
    wav = np.asarray(wav, dtype=np.float64)
    if wav.size == 0:
        raise BlankCalibrationError("cannot calibrate blank on empty audio")

    inputs = processor(wav.astype(np.float32), sampling_rate=16000, return_tensors="pt")
    input_values = inputs.input_values.to(device)
    with torch.inference_mode():
        logits = model(input_values).logits
    log_probs = torch.log_softmax(logits, dim=-1)[0]  # (T, C)

    T, C = log_probs.shape
    if T == 0 or C < 2:
        raise BlankCalibrationError(f"degenerate emission for blank calibration: T={T}, C={C}")

    rms = _frame_rms(wav, T)
    threshold = float(np.percentile(rms, 20))
    mask = rms <= threshold
    if mask.sum() < max(1, T // 10):
        mask[:] = True
    mask_t = torch.from_numpy(mask).to(log_probs.device)

    mean_lp = log_probs[mask_t].mean(dim=0)  # (C,)
    ranked_vals, ranked_ids = torch.topk(mean_lp, k=min(C, 12))
    top_scores = {int(i): float(v) for i, v in zip(ranked_ids.tolist(), ranked_vals.tolist())}
    best_id = int(ranked_ids[0].item())
    best_score = float(ranked_vals[0].item())
    second_score = float(ranked_vals[1].item()) if C > 1 else -math.inf

    chosen = best_id
    if configured_blank is not None:
        if not (0 <= configured_blank < C):
            raise BlankCalibrationError(f"configured blank {configured_blank} outside vocab {C}")
        cfg_score = float(mean_lp[configured_blank].item())
        top_scores[configured_blank] = cfg_score
        if configured_blank == best_id or (best_score - cfg_score) <= min_margin:
            chosen = configured_blank
        else:
            raise BlankCalibrationError(
                f"configured blank {configured_blank} (score {cfg_score:.3f}) loses to "
                f"{best_id} (score {best_score:.3f}) by {best_score - cfg_score:.3f} nats; "
                f"refusing to use a wrong blank"
            )

    if C > 1:
        others = torch.cat([mean_lp[:chosen], mean_lp[chosen + 1:]])
        chosen_margin = float(mean_lp[chosen].item() - others.max().item())
    else:
        chosen_margin = math.inf

    if configured_blank is None and chosen_margin < min_margin:
        raise BlankCalibrationError(
            f"ambiguous blank: chosen {chosen} margin {chosen_margin:.3f} < {min_margin}"
        )

    return BlankCalibration(
        blank_id=int(chosen),
        scores=top_scores,
        margin=float(chosen_margin),
        method="silence_posterior_full_vocab",
        notes=(
            f"best={best_id} best_score={best_score:.3f} second={second_score:.3f} "
            f"mask_frames={int(mask.sum())}/{T}"
        ),
    )
