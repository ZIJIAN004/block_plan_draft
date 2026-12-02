# block_plan_draft

Research code on speculative decoding. Each subproject is self-contained: run
its commands from inside its folder.

| folder | content |
|---|---|
| `sub1_specdec/` | multilingual prompt sets and drafter experiments for Qwen3-4B |
| `sub2_specnew/` | candidate-pool coverage measurements for Qwen3-4B (uses the sub1 prompt sets) |
| `sub3_twostage/` | staged and joint training of DSpark-layout drafters for Qwen3-4B (uses sub1 code and responses) |
