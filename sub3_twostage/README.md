# sub3_twostage

Trains DSpark-layout drafters for Qwen3-4B and writes checkpoints in the released DSpark
layout so vLLM loads them directly. Run every command below from this folder.

| stage | trains | loss on | init |
|---|---|---|---|
| `1` | backbone | backbone logits | fresh |
| `2` | Markov head | backbone + Markov bias | backbone of `runs/stage1/best`, frozen |
| `ft` | backbone + Markov head | backbone + Markov bias | all of `runs/stage2/best` |
| `joint` | backbone + Markov head | backbone + Markov bias | fresh |
| `gate` | linear gate on backbone hidden | BCE: 1 where backbone top-1 is wrong and Markov bias fixes it | all of `--init-from`, frozen |
| `fix` | Markov head | backbone + Markov bias on slots chosen by `--fix-select` | all of `--init-from`, backbone frozen |

Model and loss details are in `tsd/train.py`, `tsd/dspark.py`, and `tsd/whitebox.py`.
Default response data live in `../data/mathcode/responses` (`train.jsonl` / `val.jsonl`).

## Run

```bash
PYTHONPATH=. python -m unittest tests.test_twostage                                             # CPU tests
GPU=1 MAX_STEPS=20 EVAL_LIMIT=5 EXTRA="--eval-every 10" RUNS=runs/smoke bash scripts/train.sh   # smoke
GPU=1 RUNS=runs/mathcode bash scripts/train.sh                                                  # 1, 2, ft, joint
```

Fix stage with white-box gate weighting (`tsd/whitebox.py`):

```bash
GPU=1 RUNS=runs/mathcode GATE_CKPT=path/to/gate.pt VARIANTS="gate:0" EXTRA="--eval-limit 500" bash scripts/train_fix.sh
```

Fit white-box MicroGates (`scripts/em_estep.py`) and run per-dataset evaluation (`scripts/eval_by_dataset.py`):

```bash
PYTHONPATH=. python scripts/em_estep.py --draft runs/mathcode/stagefix_gate_keep0/best --out-dir runs/mathcode/analysis/em_r1
PYTHONPATH=. python scripts/eval_by_dataset.py --draft runs/mathcode/stagefix_gate_keep0/best --gate lam0.2=runs/mathcode/analysis/em_r1/gate_prevtf_lam0.2.pt --out runs/mathcode/analysis/by_dataset.json
```

## Speed in vLLM

`bench/` compares the pruned Markov head (`bench/prune`, patched into vLLM 0.34's DSpark) with stock vLLM on Qwen3-4B:
acceptance length and speed at fixed concurrency, saturation and equal arrival rates. Arms and options are in `bench/compare.sh`.

```bash
python -m pytest bench -q                                       # CPU tests
GPU=1 bash bench/compare.sh                                     # everything, resumable -> runs/bench/r256/report.md
GPU=1 OUT=runs/bench/smoke REPS=1 LEVELS="8" STAGES=speed bash bench/compare.sh
```
