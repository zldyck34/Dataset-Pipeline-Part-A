"""CTC forced alignment helpers: TorchAudio wrapper + fast pure-PyTorch fallback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torchaudio.functional as TAF


@dataclass
class CTCSpan:
    start: int
    end: int
    token: int
    score: float


def _merge_tokens(aligned_ids, frame_scores, blank: int) -> list[CTCSpan]:
    """Pure-Python merge of a CTC alignment path into half-open token spans."""
    spans: list[CTCSpan] = []
    T = len(aligned_ids)
    i = 0
    while i < T and aligned_ids[i] == blank:
        i += 1
    while i < T:
        if aligned_ids[i] == blank:
            i += 1
            continue
        token = int(aligned_ids[i])
        start = i
        last = i
        j = i
        while j < T and aligned_ids[j] != blank:
            if aligned_ids[j] == token:
                last = j
            if aligned_ids[j] != token:
                break
            j += 1
        end = last + 1
        score = float(frame_scores[start:end].mean().item()) if end > start else 0.0
        spans.append(CTCSpan(start=start, end=end, token=token, score=score))
        i = end
        while i < T and aligned_ids[i] == blank:
            i += 1
    return spans


def merge_aligned_tokens(aligned_ids, frame_scores, blank: int) -> list[CTCSpan]:
    """Prefer TorchAudio merge_tokens when available; else pure merge."""
    try:
        ids_t = torch.as_tensor(np.asarray(aligned_ids, dtype=np.int64), dtype=torch.long)
        scores_t = torch.as_tensor(np.asarray(frame_scores, dtype=np.float32),
                                   dtype=torch.float32)
        torch_spans = TAF.merge_tokens(ids_t, scores_t, blank=blank)
        return [
            CTCSpan(start=int(sp.start), end=int(sp.end),
                    token=int(sp.token), score=float(sp.score))
            for sp in torch_spans
        ]
    except Exception:
        return _merge_tokens(aligned_ids, frame_scores, blank)


def _viterbi_path(log_probs, targets, blank: int) -> tuple[list[int], float]:
    """CTC Viterbi, vectorised over states.

    The previous implementation used nested Python loops over T and S, which is
    unusable on long clips. This one loops over T only and does the state
    transitions as tensor operations.
    """
    T, C = log_probs.shape
    L = len(targets)
    S = 2 * L + 1
    device = log_probs.device
    dtype = log_probs.dtype
    NEG = torch.finfo(dtype).min

    # Minimum frames: one per label plus one blank between repeated labels.
    min_frames = L + sum(1 for k in range(1, L) if int(targets[k]) == int(targets[k - 1]))
    if T < min_frames:
        raise ValueError(f"target needs {min_frames} frames but emission has {T}")

    syms = torch.empty(S, dtype=torch.long, device=device)
    syms[0::2] = int(blank)
    for k, tok in enumerate(targets):
        syms[2 * k + 1] = int(tok)

    # State 2k (k>=1) may be reached by skipping state 2k-1 only when the two
    # adjacent labels differ (standard CTC rule).
    skip_ok = torch.zeros(S, dtype=torch.bool, device=device)
    for k in range(1, L):
        if int(targets[k]) != int(targets[k - 1]):
            skip_ok[2 * k] = True

    dp = torch.full((T, S), NEG, dtype=dtype, device=device)
    bp = torch.full((T, S), -1, dtype=torch.long, device=device)
    dp[0, 0] = log_probs[0, int(blank)]
    if L:
        dp[0, 1] = log_probs[0, int(targets[0])]

    ar = torch.arange(S, device=device)
    idx_s1 = (ar - 1).clamp(min=0)
    idx_s2 = (ar - 2).clamp(min=0)

    for t in range(1, T):
        prev = dp[t - 1]
        best = prev.clone()
        best_prev = ar.clone()

        cand = torch.full_like(prev, NEG)
        cand[1:] = prev[:-1]
        m = cand > best
        best = torch.where(m, cand, best)
        best_prev = torch.where(m, idx_s1, best_prev)

        cand2 = torch.full_like(prev, NEG)
        cand2[2:] = prev[:-2]
        cand2 = torch.where(skip_ok, cand2, torch.full_like(cand2, NEG))
        m = cand2 > best
        best = torch.where(m, cand2, best)
        best_prev = torch.where(m, idx_s2, best_prev)

        valid = best > NEG
        new = best + log_probs[t][syms]
        dp[t] = torch.where(valid, new, torch.full_like(new, NEG))
        bp[t] = torch.where(valid, best_prev, torch.full_like(best_prev, -1))

    if L == 0:
        final_state = 0
    else:
        final_state = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2

    score = float(dp[T - 1, final_state].item())
    states = [0] * T
    s = final_state
    for t in range(T - 1, -1, -1):
        states[t] = s
        if t > 0:
            nxt = int(bp[t, s])
            s = nxt if nxt >= 0 else s
    aligned = [int(syms[st].item()) for st in states]
    return aligned, score


def ctc_forced_align(
    emission,
    target_ids,
    blank: int,
    device: str = "cpu",
    return_backend: bool = False,
):
    """Run forced alignment.

    ``emission`` may be (1, T, C) or (T, C). Returns
    ``(aligned_ids, frame_scores, token_spans)`` and, with
    ``return_backend=True``, a fourth value ``"torchaudio"`` or ``"viterbi"``.
    """
    em = emission[0] if emission.dim() == 3 else emission
    T, C = em.shape
    ids = [int(x) for x in target_ids]
    if len(ids) == 0:
        raise ValueError("empty CTC target")
    if not (0 <= int(blank) < C):
        raise ValueError(f"blank {blank} outside vocab size {C}")
    if len(ids) > T:
        raise ValueError(f"target length {len(ids)} exceeds frames {T}")

    try:
        targets = torch.tensor([ids], dtype=torch.int32, device=device)
        input_lengths = torch.tensor([T], dtype=torch.int32, device=device)
        target_lengths = torch.tensor([len(ids)], dtype=torch.int32, device=device)
        aligned, scores = TAF.forced_align(
            em.unsqueeze(0).to(device),
            targets,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
            blank=int(blank),
        )
        aligned_ids = [int(x) for x in aligned[0].tolist()]
        frame_scores = scores[0].detach().cpu()
        spans = merge_aligned_tokens(aligned_ids, frame_scores, int(blank))
        result = (aligned_ids, frame_scores, spans)
        return result + ("torchaudio",) if return_backend else result
    except Exception as exc:
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Pure-Viterbi fallback is O(T*S); refuse absurd allocations instead of
        # silently exhausting RAM on a multi-hour clip.
        S = 2 * len(ids) + 1
        if T * S > 60_000_000:
            raise RuntimeError(
                f"torchaudio forced_align failed ({type(exc).__name__}: {exc}) and the "
                f"CTC fallback would need {T}x{S} states; split the audio or free GPU memory"
            ) from exc
        log_probs = em.detach().cpu().double()
        aligned_ids, _score = _viterbi_path(log_probs, ids, int(blank))
        frame_scores = torch.as_tensor(
            [float(log_probs[t, aligned_ids[t]].item()) for t in range(T)],
            dtype=torch.float32,
        )
        spans = merge_aligned_tokens(aligned_ids, frame_scores, int(blank))
        result = (aligned_ids, frame_scores, spans)
        return result + ("viterbi",) if return_backend else result
