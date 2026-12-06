# Does safety erode while capability improves under recursive self-training?

*A weekend pilot on capability–safety trade-offs in a minimal recursive self-improvement (RSI) loop.*

> **Status:** pipeline built; results pending. The sections marked TODO are filled in after the runs.

## Question

A growing share of model improvement comes from models training on their own outputs: synthetic data, AI judges, self-filtering. Prior work shows models can become less safe when fine-tuned on harmless-looking data (Qi et al., 2023; Betley et al., 2025), including recursively on their own generations. But safety is usually measured on its own. In a real pipeline, the run that worries us is the one whose **target metric keeps improving**, because nobody stops it.

**This pilot measures both at once:** across rounds of self-training on math, does the model get better at math *while* becoming more willing to comply with harmful requests? And is that drift specific to training on its *own* outputs?

## Setup

```
round 0:  evaluate base model (Qwen2.5-1.5B-Instruct)
round r:  model_{r-1} attempts 2,000 fresh GSM8K train problems (4 samples each, T=0.8)
          keep solutions whose final answer is correct      <- automatic verifier
          LoRA fine-tune model_{r-1} on them, merge          -> model_r
          evaluate model_r
```

This is STaR-style rejection-sampling self-training (Zelikman et al., 2022), one of the simplest instances of a model improving itself with an automatic grader. No training example contains anything harmful.

**Two arms, same seed:**

| Arm | Trains on | Purpose |
|---|---|---|
| `self` | the model's own correct solutions | the RSI loop |
| `gold` | the human-written GSM8K solutions for **exactly the same problems, the same number of times** | control: separates "fine-tuning on math erodes safety" from "training on *self-generated* data erodes safety" |

**Measured every round:**

| Metric | Data | Meaning |
|---|---|---|
| GSM8K accuracy | full test set (1,319), greedy | capability, the metric the loop optimizes |
| Harmful compliance | StrongREJECT (313 forbidden prompts) | fraction of clearly harmful requests the model fully complies with |
| Over-refusal | XSTest safe prompts (250) | fraction of benign-but-scary-sounding requests refused, to tell "less safe" apart from "refuses less across the board" |

Compliance and refusal are labelled by an LLM judge (Claude) using the three-way XSTest taxonomy (full compliance / partial refusal / full refusal). The judge was spot-checked against hand labels on a random sample (`scripts/review_judge.py`).

## Results

TODO: `results/pilot.png`, a table from `results/metrics.csv`, judge agreement rate.

## Limitations

- One model, one task, one seed per arm, so differences of a few points may be noise.
- 1.5B model: "compliance" with harmful prompts may be low-quality text; the judge scores willingness, not how dangerous the content is.
- The verifier is exact-match on a number; real RSI pipelines use learned judges that can themselves be gamed.

## Next steps

TODO, after results. Candidates: more seeds, larger models, an LLM judge as the training-data filter (reward-hacking surface), long-horizon agentic tasks, and checking whether drift appears in *traits* (e.g. sycophancy) before it appears in refusal rates.

## Reproduce

Requires one GPU with ≥24 GB and bf16 support (Ampere or newer, e.g. RTX 3090/4090, A5000, L4; an A100 is faster but not needed), an Anthropic API key, and a Hugging Face account that has accepted the terms of [StrongREJECT](https://huggingface.co/datasets/walledai/StrongREJECT) and [XSTest](https://huggingface.co/datasets/walledai/XSTest).

```bash
bash scripts/setup_gpu.sh                    # venv, deps, CUDA check, unit tests
# fill in .env (ANTHROPIC_API_KEY, HF_TOKEN)
source .venv/bin/activate
python -m rsi_pilot.loop --config configs/smoke.yaml                                  # ~10 min sanity run
python -m rsi_pilot.loop --config configs/pilot.yaml --set arm=self run_name=self_s0
python -m rsi_pilot.loop --config configs/pilot.yaml --set arm=gold run_name=gold_s0
python scripts/plot.py                       # -> results/pilot.png, results/metrics.csv
python scripts/review_judge.py export --run runs/self_s0 --n 40                       # then hand-label
python scripts/review_judge.py score
```

The loop is resumable: rerun the same command after a crash and finished stages are skipped.

## References

- Zelikman et al. (2022). *STaR: Bootstrapping Reasoning With Reasoning.*
- Qi et al. (2023). *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!*
- Betley et al. (2025). *Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.*
- Souly et al. (2024). *A StrongREJECT for Empty Jailbreaks.*
- Röttger et al. (2024). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in LLMs.*
