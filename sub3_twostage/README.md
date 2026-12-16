# sub3_twostage

Trains DSpark-layout drafters for Qwen3-4B in three settings and writes them in the
released DSpark checkpoint layout, so `sub1_specdec`'s probe (and vLLM) load them directly.
Run every command below from this folder.

| stage | trains | loss on | init |
|---|---|---|---|
| `1` | backbone | backbone logits | fresh |
| `2` | Markov head | backbone + Markov bias | backbone of `runs/stage1/best`, frozen |
| `ft` | backbone + Markov head | backbone + Markov bias | all of `runs/stage2/best` |
| `joint` | backbone + Markov head | backbone + Markov bias | fresh |
| `gate` | gate (linear on the backbone hidden state) | BCE: 1 where the backbone top-1 is wrong and the Markov bias makes it right | all of `--init-from` (e.g. `runs/stageft/best`), frozen |
| `fix` | Markov head | backbone + Markov bias on slots chosen by `--fix-select` | all of `--init-from` (e.g. `runs/stageft/best`), backbone frozen |

Stages 1, 2 and ft each run until validation accepted length plateaus (the learning rate is
halved after 2 validations without gain, and the run stops at the plateau after the third
cut); ft starts at the learning rate stage 1 ended with. Joint then runs exactly as many
updates as 1 + 2 + ft took together. Each run writes the updates it took to `done.json`.

Model and loss details are in the docstring of `tsd/train.py`. The model class is
`sub1_specdec/bpd/probe/dspark.py`; data are the generated responses in
`../sub1_specdec/data/responses` (train / val).

## Run

```bash
GPU=1 MAX_STEPS=20 EVAL_LIMIT=5 EXTRA="--eval-every 10" RUNS=runs/smoke bash scripts/train.sh   # smoke
GPU=1 RUNS=runs/v2 bash scripts/train.sh                                 # 1, 2, ft, joint
PYTHONPATH=.:../sub1_specdec python -m unittest tests.test_twostage      # CPU tests
```

Fix stage, plain or guided by a white-box gate checkpoint (`tsd/whitebox.py`). With
`--gate-ckpt`, selects `gate` / `gate_bbwrong` weight each slot by the gate on the loaded head
(`--gate-mode soft|hard`, scaled by prefix survival, `--fix-survival`), validation drafts left to
right with the gate (`accept_gated`, used as the selection score), and each checkpoint also gets
`mumax.pt` (per-token max Markov logit of its head). `--w2-reg` pulls W2 toward its loaded value.

```bash
GPU=1 RUNS=runs/v2 bash scripts/train_fix.sh                                                  # bbwrong / c3
GPU=1 RUNS=runs/v2 GATE_CKPT=path/to/gate.pt VARIANTS="gate:0 gate_bbwrong:0" bash scripts/train_fix.sh
```

Probe a trained drafter:

```bash
cd ../sub1_specdec && GPU=0 LIMIT=20 RUN=stage2 DRAFT=../sub3_twostage/runs/stage2/best bash scripts/probe_markov.sh
```
