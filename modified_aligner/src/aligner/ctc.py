"""CTC forced alignment helpers: TorchAudio wrapper + verified pure-PyTorch fallback."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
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
    # Skip leading blanks.
    while i < T and aligned_ids[i] == blank:
        i += 1
    while i < T:
        if aligned_ids[i] == blank:
            i += 1
            continue
        token = int(aligned_ids[i])
        start = i
        last = i
        # Consume until blank or different token.
        j = i
        while j < T and aligned_ids[j] != blank:
            if aligned_ids[j] == token:
                last = j
            # If a different non-blank appears, close current span.
            if aligned_ids[j] != token:
                break
            j += 1
        end = last + 1
        score = float(frame_scores[start:end].mean().item()) if end > start else 0.0
        spans.append(CTCSpan(start=start, end=end, token=token, score=score))
        i = end
        # Skip blanks.
        while i < T and aligned_ids[i] == blank:
            i += 1
    return spans


def merge_aligned_tokens(aligned_ids, frame_scores, blank: int) -> list[CTCSpan]:
    """Prefer TorchAudio merge_tokens when available; else pure merge."""
    try:
        torch_spans = TAF.merge_tokens(
            torch.tensor(aligned_ids, dtype=torch.long),
            torch.tensor(frame_scores, dtype=torch.float32),
            blank=blank,
        )
        out = []
        for sp in torch_spans:
            out.append(CTCSpan(start=int(sp.start), end=int(sp.end),
                               token=int(sp.token), score=float(sp.score)))
        return out
    except Exception:
        return _merge_tokens(aligned_ids, frame_scores, blank)


def _viterbi_path(log_probs, targets, blank: int) -> tuple[list[int], float]:
    """Pure-PyTorch CTC Viterbi. Returns aligned token-id path and total score.

    Handles repeated labels via the standard CTC state graph:
    state 2k   = blank after k labels
    state 2k+1 = label k
    """
    T, C = log_probs.shape
    L = len(targets)
    # number of states
    S = 2 * L + 1
    NEG = float("-inf")
    # dp[t, s]
    dp = torch.full((T, S), NEG, dtype=torch.float64)
    bp = torch.full((T, S), -1, dtype=torch.long)

    def sym(s_idx: int) -> int:
        if s_idx % 2 == 0:
            return blank
        return int(targets[s_idx // 2])

    # init
    dp[0, 0] = log_probs[0, blank]
    if L > 0:
        dp[0, 1] = log_probs[0, int(targets[0])]

    for t in range(1, T):
        for s in range(S):
            # candidates
            best_val = dp[t - 1, s]
            best_prev = s
            if s > 0 and dp[t - 1, s - 1] > best_val:
                best_val = dp[t - 1, s - 1]
                best_prev = s - 1
            if (
                s > 1
                and s % 2 == 0
                and (s // 2) < L
                and (s // 2 - 1) >= 0
                and int(targets[s // 2]) != int(targets[s // 2 - 1])
                and dp[t - 1, s - 2] > best_val
            ):
                best_val = dp[t - 1, s - 2]
                best_prev = s - 2
            if best_val == NEG:
                continue
            dp[t, s] = best_val + log_probs[t, sym(s)]
            bp[t, s] = best_prev

    # terminal: last blank or last label
    if L == 0:
        final_state = 0
    else:
        if dp[T - 1, S - 1] >= dp[T - 1, S - 2]:
            final_state = S - 1
        else:
            final_state = S - 2

    score = float(dp[T - 1, final_state].item())
    # backtrack
    path_states = [0] * T
    s = final_state
    for t in range(T - 1, -1, -1):
        path_states[t] = s
        s = int(bp[t, s]) if t > 0 else s
        if s < 0:
            s = path_states[t]
    # Actually backtrack properly:
    s = final_state
    states = [0] * T
    for t in range(T - 1, -1, -1):
        states[t] = s
        if t > 0:
            s = int(bp[t, s])
            if s < 0:
                s = states[t]
    aligned = [sym(st) for st in states]
    return aligned, score


def ctc_forced_align(emission, target_ids, blank: int, device: str = "cpu"):
    """Run forced alignment.

    ``emission`` may be (1, T, C) or (T, C). Returns (aligned_ids_list, frame_scores, token_spans).
    Uses TorchAudio when available; falls back to pure Viterbi.
    """
    if emission.dim() == 3:
        em = emission[0]
    else:
        em = emission
    T, C = em.shape
    ids = [int(x) for x in target_ids]
    if len(ids) == 0:
        raise ValueError("empty CTC target")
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
            blank=blank,
        )
        aligned_ids = [int(x) for x in aligned[0].tolist()]
        frame_scores = scores[0].detach().cpu()
        spans = merge_aligned_tokens(aligned_ids, frame_scores, blank)
        return aligned_ids, frame_scores, spans
    except Exception:
        # Fallback to pure Viterbi.
        log_probs = em.detach().cpu().double()
        aligned_ids, score = _viterbi_path(log_probs, ids, blank)
        # Build per-frame score as the chosen token logprob.
        frame_scores = torch.tensor(
            [float(log_probs[t, aligned_ids[t]].item()) for t in range(T)],
            dtype=torch.float32,
        )
        spans = merge_aligned_tokens(aligned_ids, frame_scores, blank)
        return aligned_ids, frame_scores, spans
