from __future__ import annotations

import math

import numpy as np

MIN_VOICED = 10


def speaker_median_f0(f0_tracks: list[np.ndarray]) -> float:
    v = np.concatenate([f[f > 0] for f in f0_tracks]) if f0_tracks else np.array([])
    return float(np.median(v)) if len(v) >= MIN_VOICED else float("nan")


def pitch_groups(spk_f0: dict[str, float], threshold_hz: float) -> dict[str, str]:
    return {s: ("low" if f < threshold_hz else "high")
            for s, f in spk_f0.items() if math.isfinite(f)}


def choose_targets(groups: dict[str, str]) -> dict[str, dict[str, str | None]]:
    by = {g: sorted(s for s, gg in groups.items() if gg == g) for g in ("low", "high")}
    out = {}
    for g, members in by.items():
        other = by["high" if g == "low" else "low"]
        for i, s in enumerate(members):
            same = members[(i + 1) % len(members)] if len(members) > 1 else None
            cross = other[i % len(other)] if other else None
            out[s] = {"same": same, "cross": cross}
    return out


def expected_shift_st(f0_target: float, f0_source: float, max_abs: float) -> float:
    st = 12.0 * math.log2(f0_target / f0_source)
    return float(max(-max_abs, min(max_abs, st)))


def world_shift(wav: np.ndarray, sr: int, semitones: float, f0_min: float = 50.0,
                f0_max: float = 550.0) -> np.ndarray:
    import pyworld as pw
    x = wav.astype(np.float64)
    f0, t = pw.dio(x, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=5.0)
    f0 = pw.stonemask(x, f0, t, sr)
    if (f0 > 0).sum() < MIN_VOICED:
        raise ValueError("utterance has too few voiced frames for F0 manipulation")
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    y = pw.synthesize(np.ascontiguousarray(f0 * 2.0 ** (semitones / 12.0)), sp, ap, sr, 5.0)
    y = y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
    return y.astype(np.float32)


def contour_corr(f0_out: np.ndarray, f0_ref: np.ndarray) -> float:
    n = min(len(f0_out), len(f0_ref))
    a, b = f0_out[:n], f0_ref[:n]
    m = (a > 0) & (b > 0)
    if m.sum() < MIN_VOICED:
        return float("nan")
    la, lb = np.log(a[m]), np.log(b[m])
    if la.std() == 0 or lb.std() == 0:
        return float("nan")
    return float(np.corrcoef(la, lb)[0, 1])
