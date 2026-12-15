from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("-n", type=int, default=200, help="0 = the whole split")
    ap.add_argument("--dataset", default="openslr/librispeech_asr")
    ap.add_argument("--config", default="clean")
    ap.add_argument("--split", default="test")
    ap.add_argument("--expect", type=int, default=None,
                    help="refuse unless exactly this many utterances were written (2620 for test-clean)")
    args = ap.parse_args()

    import io

    import soundfile as sf
    from datasets import Audio, load_dataset

    args.out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)
    # Decode audio bytes with soundfile directly - avoids the torchcodec
    # dependency HF datasets requires for its own audio decoding.
    ds = ds.cast_column("audio", Audio(decode=False))
    n = 0
    for ex in ds:
        audio = ex["audio"]
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32",
                          always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if not ex.get("id") or not str(ex.get("text", "")).strip():
            raise SystemExit(f"example {n} has no id or no transcript: refusing to write an "
                             "unaligned eval item")
        stem = f"{n:04d}_{ex['id']}"
        sf.write(args.out / f"{stem}.wav", wav, sr)
        (args.out / f"{stem}.txt").write_text(ex["text"], encoding="utf-8")
        n += 1
        if args.n and n >= args.n:
            break
    print(f"Wrote {n} utterances to {args.out}", flush=True)
    if args.expect is not None and n != args.expect:
        print(f"ERROR: expected {args.expect} utterances, wrote {n}", flush=True)
        os._exit(1)
    os._exit(0)


if __name__ == "__main__":
    main()
