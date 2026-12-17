# block_plan_draft

Training and white-box gating code for DSpark-layout block drafters on Qwen3-4B.

| folder | content |
|---|---|
| `sub3_twostage/` | staged/joint drafter training, white-box pruning, MicroGate fitting, and gated evaluation |
| `data/` | untracked local datasets (e.g., `data/mathcode/responses/{train,val}.jsonl`) |

Historical `sub1_specdec/` and `sub2_specnew/` snapshots are preserved at git tag `archive-sub1-sub2`.
