from __future__ import annotations

import torch


def algorithmic_latency_ms(fact_cfg, voc_cfg) -> float | None:
    enc, a = fact_cfg.encoder, fact_cfg.audio
    if not enc.causal or enc.ssl_model:
        return None
    if not voc_cfg.causal:
        return None
    frame_ms = 1000.0 * a.hop_length / a.sample_rate
    token = (enc.frame_stack - 1) * frame_ms
    chunk = (enc.chunk_tokens - 1) * enc.frame_stack * frame_ms
    stft = 1000.0 * (a.win_length // 2) / a.sample_rate
    istft = (voc_cfg.n_fft // voc_cfg.audio.hop_length - 2) * frame_ms
    gen = voc_cfg.lookahead * frame_ms + istft
    return token + chunk + stft + gen


@torch.no_grad()
def measure_ms(fact, gen, mel_fn, ref_mel: torch.Tensor, n_samples: int, probe_from: int,
               probe_len: int, step: int = 60) -> float:
    from ..train.stage_d_wave_decoder import fact_condition
    s = fact.cfg.encoder.frame_stack
    sr = fact.cfg.audio.sample_rate
    wav = 0.1 * torch.randn(1, n_samples, generator=torch.Generator().manual_seed(0))

    def run(w):
        mel = mel_fn(w)
        mel = mel[:, : mel.shape[1] // s * s]
        torch.manual_seed(5)  # the capped residual adds channel noise
        return gen(fact_condition(fact, mel, ref_mel=ref_mel))

    y = run(wav)
    worst = 0
    for tau in range(probe_from, probe_from + probe_len, step):
        w2 = wav.clone()
        w2[0, tau] += 1.0
        changed = ((run(w2) - y).abs() > 0).nonzero()
        if len(changed):
            worst = max(worst, tau - int(changed[:, 1].min()))
    return 1000.0 * worst / sr
