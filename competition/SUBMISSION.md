# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, nebius, baseten, openrouter, firecrawl
- Team lead: @romilp619
- Branch of the public fork that holds the final code: work

## What changed and why

A LoRA on Ministral 3 8B that triages hits of the BountyForge secret scanner for bug bounty hunters. It reads one
hit (the rule, the value and 200 characters of code) and labels it `real_secret`, `public_by_design`,
`test_or_placeholder` or `false_positive` with a one-line reason, so a hunter reads the few real leaks instead of
hundreds of public keys and base64 images. It is trained with Halo's own `scripts/training/sft.py` from the recipe
`examples/sft/ministral3/ministral3-8b-bountyforge-triage-lora.yaml`; the data, eval and Modal launchers are in
`bountyforge_triage/`, and no file of Halo itself changes. The data is what BountyForge's regexes report on 450 npm
packages and on the JavaScript of 500 public bug bounty hosts: fake credentials of known label planted into real
code, plus natural and live findings labelled by a three-model vote, split by package or host.

## Result

Triage accuracy on the test split of `R0W8L/bountyforge-secret-triage` (2,095 findings): **0.6372 for the base
model, 0.9928 with the adapter**. Greedy decoding, at most 96 new tokens, batch 32, bf16, one H100, Halo 1.3.0 image;
3 runs a side (eval seeds 0, 1 and 2 gave identical scores); training seed 42.

- Macro-F1: 0.6122 → 0.9924
- Real secrets caught: 0.9561 → 1.0
- Noise removed (non-secrets not called `real_secret`): 0.6953 → 0.9993
- The 349 live bug bounty rows, from sites no training row comes from: accuracy 0.6074 → 0.9599, noise removed
  0.7994 → 0.9971
- General skills, seeded samples: MMLU (500) 0.678 → 0.682, GSM8K (200) 0.9 → 0.875

On the same 349 live rows, hosted models score: Gemini 3.8 Flash 0.977, Claude Sonnet 5.5 0.966, Mistral Large 0.926,
GPT-5.6 0.908, Ministral 8B API 0.648.

## How to reproduce

```bash
python bountyforge_triage/evaluate.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter R0W8L/ministral3-8b-bountyforge-triage-lora --data R0W8L/bountyforge-secret-triage --split test --seed 0 --out /tmp/bountyforge-eval.json
```

One H100, 5.2 minutes with a cold model download and no token. Drop `--adapter` for the base model. Training:
`python scripts/training/sft.py examples/sft/ministral3/ministral3-8b-bountyforge-triage-lora.yaml` (one H100).

## What it builds on

- [arkadiyt/bounty-targets-data](https://github.com/arkadiyt/bounty-targets-data): the scopes of public HackerOne
  and Bugcrowd programs
- [llama.cpp](https://github.com/ggml-org/llama.cpp): GGUF conversion and quantization of the merged model
- BountyForge (the team lead's own tool) supplies the scanner whose output the model triages

## Limits

- Labels of npm and live rows come from a three-model vote, not human review.
- Live test rows hold no `real_secret`, since real leaks are withheld from the dataset; recall on real leaks rests
  on 18 private findings, 14 of them caught.
- It covers only what BountyForge's regexes report in JavaScript.
- The Q4_K_M GGUF was not scored separately.
- GSM8K is 2.5 points lower (5 of 200 problems).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @romilp619, 2026-12-08
