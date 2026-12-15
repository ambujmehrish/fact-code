from __future__ import annotations

import math

import torch

from .wer import word_edit_distance


def token_lengths(batch, t_tok: int, frame_stack: int) -> torch.Tensor:
    if batch.mel_lengths is None:
        return torch.full((batch.mel.shape[0],), t_tok, dtype=torch.long)
    return (batch.mel_lengths.cpu() // frame_stack).clamp(min=1, max=t_tok)


def valid_indices(indices: torch.Tensor, lengths: torch.Tensor,
                  rate_divisor: int = 1) -> torch.Tensor:
    idx = indices.cpu()
    keep = [(int(n) + rate_divisor - 1) // rate_divisor for n in lengths]
    return torch.cat([idx[i, :k] for i, k in enumerate(keep)])


def codebook_stats(indices: torch.Tensor, codebook_size: int) -> dict:
    counts = torch.bincount(indices.flatten(), minlength=codebook_size).float()
    probs = counts / counts.sum().clamp_min(1)
    nz = probs[probs > 0]
    return {
        "codebook_size": codebook_size,
        "tokens": int(counts.sum()),
        "codes_used": int((counts > 0).sum()),
        "utilization": float((counts > 0).float().mean()),
        "perplexity": float(math.exp(float(-(nz * nz.log()).sum()))),
    }


@torch.no_grad()
def greedy_byte_cer(model, batches: list, device: str) -> float:
    total_dist = total_ref = 0
    s = model.cfg.encoder.frame_stack
    for batch in batches:
        ssl = batch.ssl.to(device) if getattr(batch, "ssl", None) is not None else None
        out = model.encode_mel(batch.mel.to(device), ssl, lengths=batch.mel_lengths)  # SSL-input models need their features
        emb = out.primary_emb()
        lengths = token_lengths(batch, emb.shape[1], s)
        hyps = model.ctc_head.greedy_decode(emb, token_lengths=lengths)
        for i, hyp in enumerate(hyps):
            n = int(batch.text_lengths[i])
            if n == 0:
                continue
            total_dist += word_edit_distance(batch.text[i, :n].tolist(), hyp)
            total_ref += n
    return total_dist / max(1, total_ref)
