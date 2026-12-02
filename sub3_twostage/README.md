# sub3_twostage

Trains DSpark-layout drafters for Qwen3-4B in three settings and writes them in the
released DSpark checkpoint layout, so `sub1_specdec`'s probe (and vLLM) load them directly.
Run every command below from this folder.

| stage | trains | loss on | init |
|---|---|---|---|
| `1` | backbone | backbone logits | fresh |
| `2` | Markov head | backbone + Markov bias | backbone of `runs/stage1/best`, frozen |
| `joint` | backbone + Markov head | backbone + Markov bias | fresh |

Model and loss details are in the docstring of `tsd/train.py`. The model class is
`sub1_specdec/bpd/probe/dspark.py`; data are the generated responses in
`../sub1_specdec/data/responses` (train / val).

## Run

```bash
GPU=1 MAX_STEPS=20 EVAL_LIMIT=5 RUNS=runs/smoke bash scripts/train.sh   # smoke
GPU=1 bash scripts/train.sh                                              # stage 1, stage 2, joint
PYTHONPATH=.:../sub1_specdec python -m unittest tests.test_twostage      # CPU tests
```

Joint training runs `EPOCHS1 + EPOCHS2` epochs (default 3 + 1), the same number of updates as
the two stages together. Probe a trained drafter:

```bash
cd ../sub1_specdec && GPU=0 LIMIT=20 RUN=stage2 DRAFT=../sub3_twostage/runs/stage2/best bash scripts/probe_markov.sh
```
