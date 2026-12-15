from __future__ import annotations

import contextlib
import os
import random

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..data.preprocess import load_audio


class RandomSegments(IterableDataset):
    def __init__(self, manifest: str, sample_rate: int, segment: int, seed: int,
                 rank: int = 0, step_offset: int = 0, gain_db: tuple = (-6.0, -1.0),
                 max_fail_rate: float = 0.01, max_segment: int | None = None):
        self.manifest = manifest
        self.sample_rate = sample_rate
        self.segment = segment
        self.max_segment = max_segment
        self.seed = seed
        self.rank = rank
        self.step_offset = step_offset
        self.gain_db = gain_db
        self.max_fail_rate = max_fail_rate
        self.manifests = [m for m in str(manifest).split(",") if m]
        self.sizes = [os.path.getsize(m) for m in self.manifests]
        for m, n in zip(self.manifests, self.sizes):
            if n == 0:
                raise ValueError(f"empty manifest {m}")
        if not self.manifests:
            raise ValueError("no manifest given")
        self.size = sum(self.sizes)

    def shares(self) -> dict[str, float]:
        return {m: n / self.size for m, n in zip(self.manifests, self.sizes)}

    def _rng(self) -> random.Random:
        info = get_worker_info()
        wid = info.id if info else 0
        return random.Random(f"{self.seed}/{self.rank}/{wid}/{self.step_offset}")

    def _draw_path(self, fhs, rng: random.Random) -> str:
        while True:
            pos = rng.randrange(self.size)
            for fh, n in zip(fhs, self.sizes):
                if pos < n:
                    break
                pos -= n
            fh.seek(pos)
            fh.readline()  # finish the partial line
            line = fh.readline()
            if line.strip():
                return line.split(b"\t", 1)[0].decode("utf-8").strip()

    def __iter__(self):
        rng = self._rng()
        tries = fails = 0
        with contextlib.ExitStack() as stack:
            fhs = [stack.enter_context(open(m, "rb")) for m in self.manifests]
            while True:
                path = self._draw_path(fhs, rng)
                tries += 1
                try:
                    wav = load_audio(path, self.sample_rate)
                except RuntimeError as e:
                    fails += 1
                    if tries >= 1000 and fails > self.max_fail_rate * tries:
                        raise RuntimeError(f"{fails}/{tries} manifest audio files unreadable "
                                           f"(last: {e})") from e
                    continue
                if len(wav) < self.segment:
                    continue  # shorter than one training segment
                peak = float(np.abs(wav).max())
                if peak < 1e-4:
                    continue  # digital silence: no signal to learn from
                gain = 10 ** (rng.uniform(*self.gain_db) / 20)
                n = self.segment if self.max_segment is None else min(len(wav), self.max_segment)
                start = rng.randrange(len(wav) - n + 1)
                seg = wav[start:start + n] * (gain / peak)
                yield torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))


def load_dev_utterances(manifest: str, n: int, sample_rate: int,
                        max_seconds: float = 10.0) -> list[tuple[str, torch.Tensor]]:
    out = []
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            path = line.split("\t", 1)[0].strip()
            wav = load_audio(path, sample_rate)[: int(max_seconds * sample_rate)]
            out.append((path, torch.from_numpy(wav)))
            if len(out) >= n:
                break
    if len(out) < n:
        raise ValueError(f"{manifest} has only {len(out)} utterances (< {n})")
    return out
