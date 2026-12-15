# FaCT: Factorized Causal Tokenizer

Causal speech tokenizer with separate content and prosody token streams (12.5 Hz, 0.28 kbps), a capped continuous residual and a global speaker vector.

```bash
pip install -e ".[audio,eval,dev]"        # speaker loss also needs: pip install speechbrain
pytest

python -m fact.data.preprocess --manifest train.tsv --out shards/ --config configs/fact_base.yaml --workers 32
python -m fact.train.stage_a --config configs/fact_base.yaml --shards shards/ --ckpt-dir runs/fact
python -m fact.train.stage_d_wave_decoder --fact-ckpt runs/fact/step_0400000.pt \
    --manifest train.tsv --dev-manifest dev.tsv --ckpt-dir runs/decoder --set vocoder.causal=1 --set vocoder.lookahead=4
python scripts/eval_baselines.py --baselines "fact_wave:decoder=runs/decoder/step_0250000.pt:view=discrete_only" \
    --eval-dir <eval wavs> --out results/ --wer-model large-v3 --utmos --sim
```

`slurm/` holds the cluster job scripts (set `--account`, `FACT_ENV` and paths for your site).
