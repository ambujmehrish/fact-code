from __future__ import annotations

from pathlib import Path

import torch


def load_eval_wavs(eval_dir: Path, limit: int | None) -> list[tuple[str, torch.Tensor, int]]:
    import soundfile as sf
    paths = sorted(p for p in eval_dir.rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    if limit:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No .wav/.flac under {eval_dir}")
    out = []
    for p in paths:
        wav, sr = sf.read(p, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        out.append((str(p.relative_to(eval_dir)), torch.from_numpy(wav), sr))
    return out


def load_eval_manifest(manifest: Path, limit: int | None,
                       sample_rate: int) -> list[tuple[str, torch.Tensor, int]]:
    from ..data.preprocess import load_audio
    out = []
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            path = line.split("\t", 1)[0]
            out.append((Path(path).stem, torch.from_numpy(load_audio(path, sample_rate)),
                        sample_rate))
            if limit and len(out) >= limit:
                break
    if not out:
        raise FileNotFoundError(f"no entries in {manifest}")
    return out


def load_transcripts(eval_dir: Path | None = None,
                     manifest: Path | None = None) -> dict[str, str]:
    texts: dict[str, str] = {}
    if manifest is not None:
        with open(manifest, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    path, _, text = line.rstrip("\n").partition("\t")
                    texts[Path(path).stem] = text
    elif eval_dir is not None:
        for p in sorted(eval_dir.rglob("*.txt")):
            for ext in (".wav", ".flac"):
                if p.with_suffix(ext).exists():
                    texts[str(p.with_suffix(ext).relative_to(eval_dir))] = \
                        p.read_text(encoding="utf-8").strip()
    return texts


def speaker_key(rel: str) -> str:
    import re
    stem = Path(rel).stem
    m = re.fullmatch(r"([A-Z]{2}_B\d+_S\d+)_W\d+", stem)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(?:\d+_)?(\d+)-\d+-\d+", stem)
    if m:
        return m.group(1)
    raise ValueError(f"cannot read a speaker id from eval key {rel!r}")


def reference_partners(keys: list[str], skip_singletons: bool = False) -> dict[str, str]:
    if len(set(keys)) != len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1})[:5]
        raise ValueError(f"duplicate eval keys {dup}: a key could be paired with itself")
    by_spk: dict[str, list[str]] = {}
    for k in sorted(keys):
        by_spk.setdefault(speaker_key(k), []).append(k)
    single = [s for s, ks in by_spk.items() if len(ks) < 2]
    if skip_singletons:
        by_spk = {s: ks for s, ks in by_spk.items() if len(ks) >= 2}
    elif single:
        raise ValueError(f"{len(single)} of {len(by_spk)} speakers have one utterance only; "
                         "'other' needs a second utterance per speaker (use prefix:<s>)")
    partners = {k: ks[(i + 1) % len(ks)] for ks in by_spk.values() for i, k in enumerate(ks)}
    assert all(k != v for k, v in partners.items())  # never the target itself
    return partners


def reference_partner_lists(keys: list[str], n: int, skip_singletons: bool = False) -> dict[str, list[str]]:
    if n < 1:
        raise ValueError(f"n={n}: need at least one reference")
    first = reference_partners(keys, skip_singletons=skip_singletons)
    by_spk: dict[str, list[str]] = {}
    for k in sorted(first):
        by_spk.setdefault(speaker_key(k), []).append(k)
    out = {k: [ks[(i + j) % len(ks)] for j in range(1, min(n, len(ks) - 1) + 1)]
           for ks in by_spk.values() for i, k in enumerate(ks)}
    assert all(v[0] == first[k] and k not in v for k, v in out.items())
    return out


def cross_speaker_partners(keys: list[str]) -> dict[str, str]:
    if len(set(keys)) != len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1})[:5]
        raise ValueError(f"duplicate eval keys {dup}")
    by_spk: dict[str, list[str]] = {}
    for k in sorted(keys):
        by_spk.setdefault(speaker_key(k), []).append(k)
    spks = sorted(by_spk)
    if len(spks) < 2:
        raise ValueError("cross-speaker references need at least two speakers")
    out = {}
    for j, s in enumerate(spks):
        nxt = by_spk[spks[(j + 1) % len(spks)]]
        for i, k in enumerate(by_spk[s]):
            out[k] = nxt[i % len(nxt)]
    assert all(speaker_key(k) != speaker_key(v) for k, v in out.items())
    return out
