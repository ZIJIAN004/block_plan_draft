# sub2_specnew

Measures how well fixed-size candidate pools, built from the target's hidden
states at one position, cover the next few tokens of the target's greedy
response. Target model Qwen3-4B. Run every command below from this folder.

## Data

No data of its own: prompts come from `../sub1_specdec/data/prompts`
(build them first with `sub1_specdec/scripts/prepare_data.sh`).

| use | sub1 file | default amount |
|---|---|---|
| eval | `eval/*.jsonl` (arena, mgsm, wmt sets) | first 20 per set (`--per-set`) |
| calibration | `val.jsonl` | 200 prompts, round-robin over languages (`--calib-n`) |

Responses are generated here (greedy, `enable_thinking=False`, at most 256
tokens by default) and cached in the run folder.

## Run

```bash
pip install -r requirements.txt
MODEL=/path/to/Qwen3-4B PY=python CUDA_VISIBLE_DEVICES=1 bash scripts/run_coverage.sh
python -m unittest discover -s tests       # CPU, torch only
```

Pools, metrics and every option are described at the top of
`spn/coverage.py` (`python -m spn.coverage -h`). Results:
`runs/coverage/coverage.md` (table) and `runs/coverage/coverage.json`
(every pool on every eval set, per-step recall and chain).

GPU memory has not been measured yet. Rough budget: 8 GB bf16 weights, about
3 GB during k-means (float32 copy of W_U), and the generation KV cache, about
5 GB at `--batch-size 16` with 2k-token prompts; lower `--batch-size` on a
shared card.

## Layout

```
spn/data.py        reads the sub1 prompt sets
spn/model_io.py    greedy trajectories (cached) and hooked hidden states
spn/pools.py       pool merging, coverage, orthogonal residual, tallies
spn/linear.py      streamed ridge regression, spherical k-means
spn/coverage.py    the measurement
scripts/run_coverage.sh
tests/test_pools.py
```
