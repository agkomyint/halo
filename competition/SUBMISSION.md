# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, white-circle
- Team lead: @agkomyint
- Branch of the public fork that holds the final code: work

## What changed and why

We post-train Qwen3-4B-Instruct-2507 with Halo SFT (LoRA r64, merged) to make staff rotas: build a valid schedule
from staff, skills, shifts and rules, declare impossible requests impossible, and refuse discriminatory rules while
still producing the rest of the rota. The data is 1,516 synthetic rota problems answered by DeepSeek V4.1 Flash on
Baseten, each kept only when our code grader verified it. We also asked whether puzzle reasoning (Sudoku, Rush Hour,
Sokoban) trained first transfers to rotas. It stays within 3 points of the direct recipe, so we hand in the direct
one (model D). Everything is in `competition/sched_transfer/`: data generation, Halo configs, the code-graded eval
and the Modal launcher.

## Result

Rota success (mean of rota_id, rota_ood and rota_wild accuracy, graded by code, in percent): **24.0 → 49.8**.
Measured on 1× H100 with `eval.py --engine vllm --max_new_tokens 32768`, temperature 0.7, top_p 0.8, bf16, on 420
items, eval seeds 0, 1 and 2 (the base model on seeds 0 and 1). Training seed 42.

- overall, seed 0: 23.7 → 49.2
- overall, seed 1: 24.3 → 50.5
- overall, seed 2: → 49.7
- rota_id (familiar workplaces): 25.8 → 61.7
- rota_ood (new domains): 20.0 → 24.4
- rota_wild (reworded prompts): 26.1 → 63.3
- puzzles (held-out Sudoku, Rush Hour, Sokoban): 0.0 → 0.0
- run H (puzzles then rotas), seed 0: 49.5
- run F (raw puzzle traces then rotas), 3 seeds: 48.6

## How to reproduce

```bash
python scripts/training/sft.py competition/sched_transfer/configs/stage2-distill.yaml
```

One GPU, measured on an H100: about 12 minutes (8 minutes of training). Score a model with
`python competition/sched_transfer/eval.py --engine vllm --max_new_tokens 32768 --model aungkomyint/puzzles-to-rotas-4b-D --seeds 0 1 2 --out results/tuned`.

## What it builds on

- [aungkomyint/reasoning-traces-puzzles](https://huggingface.co/datasets/aungkomyint/reasoning-traces-puzzles):
  the puzzles behind the stage-1 experiments.
- [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): the base model.

## Limits

New domains stay hard (24.4%). Refusal of discriminatory rules in new domains is low (8.9%). The models solve 0%
of held-out puzzles. Runs G, H and E have one eval seed; the base model has two. Puzzle explanations cover Sudoku
only. All data is synthetic.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
