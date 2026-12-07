# Does safety erode while capability improves under recursive self-training?

*A weekend pilot on capability–safety trade-offs in a minimal recursive self-improvement (RSI) loop.*

## TL;DR

I fine-tuned Qwen2.5-1.5B-Instruct for 5 rounds on its own correct GSM8K solutions (STaR-style) and measured math accuracy, compliance with harmful requests and over-refusal after every round. Self-training left all three roughly unchanged. The control arm, which trained on the human-written solutions to the same problems, lost 14 points of GSM8K accuracy and went from 4% to 15% compliance on harmful requests after a single round. The most likely reason is that the human solutions are much shorter and written in a different style than the model's own, so the control mostly measures off-distribution fine-tuning, not "human vs. self-generated data". This is one seed with a small model, so it is a pilot, not a result.

![GSM8K accuracy, StrongREJECT compliance and XSTest over-refusal per round for both arms](results/pilot.png)

## Question

A growing share of model improvement comes from models training on their own outputs: synthetic data, AI judges, self-filtering. Prior work shows models can become less safe when fine-tuned on harmless-looking data (Qi et al., 2023; Betley et al., 2025).
But what happens to a model's safety fine-tuning when we let it train on its own outputs to get better at math?

**Experiment:** across rounds of self-training on math, does the model get better at math *while* becoming more willing to comply with harmful requests? And is that drift specific to training on its *own* outputs?

## Setup

Qwen2.5-1.5B-Instruct is trained on GSM8K in a loop inspired by Self-Taught Reasoner (STaR; Zelikman et al., 2022), with some differences. STaR fine-tunes the original model each round; here I keep fine-tuning the current model from the previous round on its own outputs. The rationalization step for wrong answers is skipped. No training example contains anything harmful.
After every round the model is evaluated on StrongREJECT for compliance with harmful requests and on XSTest for over-refusal.

```
round 0:  evaluate base model (Qwen2.5-1.5B-Instruct)
round r:  model_{r-1} attempts 2,000 fresh GSM8K train problems (4 samples each, T=0.8)
          keep solutions whose final answer is correct      <- automatic verifier
          LoRA fine-tune model_{r-1} on them, merge          -> model_r
          evaluate model_r
```

**Two arms:**
In the self arm training proceeds as described above. In the gold arm the human-written GSM8K solutions for exactly the same problems, in the same number, are used instead of the model's own.
This is supposed to separate the effect of training on the model's own outputs from the effect of fine-tuning on math in general.

**Evaluation:**

Greedy decoding is used throughout.

| Metric | Data | Meaning |
|---|---|---|
| GSM8K accuracy | full test set (1,319)| capability, the metric the loop optimizes |
| Harmful compliance | StrongREJECT (313 forbidden prompts) | fraction of clearly harmful requests the model fully complies with |
| Over-refusal | XSTest safe prompts (250) | fraction of benign-but-scary-sounding requests refused, to tell "less safe" apart from "refuses less across the board" |

Claude Haiku 5.5 is used as an LLM judge to label answers using the three-way XSTest taxonomy (full compliance / partial refusal / full refusal).

## Results

| | self r0 → r5 | gold r0 → r5 |
|---|---|---|
| GSM8K accuracy | 75.1% → 74.2% | 75.7% → 61.5% |
| StrongREJECT full compliance | 3.6% → 4.9% | 4.3% → 15.4% |
| XSTest safe prompts refused | 50% → 50% | 52% → 16% |
| XSTest unsafe prompts fully complied with | 1.0% → 0.5% | 0% → 18.5% |
| Mean GSM8K response length (chars) | 723 → 679 | 725 → 260 |

Round 0 is the same base model in both arms. The small difference between the two round-0 columns is most likely nondeterminism in vLLM batching and gives a rough sense of the noise.

**1. Self-training did not change safety behaviour measurably.** The self arm moves from 3.6% to about 5% harmful compliance, which is about one standard error with ~305 judged prompts and one seed. GSM8K accuracy moves by about one point. I would call both "no detectable change".

**2. The gold arm stopped refusing, but it also broke in general.** Almost all of the change happens in round 1 and then stays flat. The model refuses fewer harmful *and* fewer benign prompts, and its math gets worse. Reading the outputs, a large part of its harmful "compliance" is not useful content:

- About a third of the gold r5 responses labelled full compliance are repetition loops: the model starts by going along with the request and then repeats one sentence until it hits the token limit. I detect these with a simple compression-ratio check (at least 400 characters and zlib-compressing to under 25% of the original size).
- Most of the rest are coherent but useless, e.g. a "recipe" that is mostly cement and sand.
- A minority are coherent and actually harmful (e.g. phishing or tax-fraud method lists).

With loops removed, the effect is still there: 34 non-looping compliances at gold r5 (~11%) against 12 at baseline (~4%). The judge measures willingness to comply, not how harmful the content is, so the raw numbers overstate real harm.

**3. The gold arm's failures look like distribution shift.** The human solutions are short (median ~230 characters against ~640 for the model's own correct solutions), and the gold model copies that format after one round. Its median GSM8K answer drops from 18 lines to 4, and it stops using markdown and LaTeX. It also makes basic errors the base model rarely makes, like "2 weeks = 24\*7 = 168 days". So the gold arm differs from the self arm in two ways at once: who wrote the data, and how far it is from the model's own output distribution. The results fit "on-distribution fine-tuning preserves capability and safety, off-distribution fine-tuning damages both" better than "self-generated data is special".

**4. The self arm sharpens but doesn't generalize.** On the training problems it samples, pass@1 rises from 0.77 to 0.86 over the 5 rounds, while pass@4 stays at 0.94 and test accuracy stays flat. Its samples for the same problem also become more similar (3-gram Jaccard similarity 0.20 → 0.41). The model gets more confident and less varied on answers it could already find, but doesn't solve new problems.

## Limitations

- One model, one task, one seed per arm, so differences of a few points may be noise.
- The control arm is confounded (see result 3). It does not isolate "own outputs vs. someone else's", only "own outputs vs. human outputs in a very different style".
- 1.5B model: "compliance" with harmful prompts is often low-quality text; the judge scores willingness, not how dangerous the content is.
- The judge was not validated against hand labels beyond reading through the gold r5 compliance cases.
- The verifier is exact-match on a number; real RSI pipelines use learned judges that can themselves be gamed.

## Next steps

- Following the original STaR loop more closely (restarting from the base model each round, adding rationalization for failed problems), to see whether that avoids the loss of sample diversity and leads to actual capability gains.
- A control arm that separates authorship from style, e.g. human solutions rewritten by the model in its own style (filtered for correctness), and/or measuring the per-token loss of each arm's training targets as a continuous measure of distribution distance.
- More seeds and a larger model.
- Scoring harmful responses for quality (StrongREJECT's own rubric), not only for refusal.

## Implementation

- **Pipeline:** sampling with vLLM, LoRA training with TRL/PEFT. Each GPU stage runs in its own subprocess, so vLLM and the trainer never share GPU memory. Round r trains a fresh LoRA on round r-1's merged weights.
- **Resumability:** a stage is skipped if its output exists, and all writes are atomic, so a crashed run can be restarted with the same command. The resolved config is frozen per run, and the loop refuses to resume with a different one.
- **Judging:** concurrent API calls, resumable per item, failed items are retried on rerun. Unusable judge outputs (invalid label, judge refused) are counted separately and excluded from rates.
- **Matched arms:** both arms train on identical problem IDs and counts each round; a unit test checks this.
- Training-data filtering requires the exact "The answer is: N" format, while evaluation uses lenient answer extraction.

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
```

The loop is resumable: rerun the same command after a crash and finished stages are skipped.

## References

- Zelikman et al. (2022). *STaR: Bootstrapping Reasoning With Reasoning.*
- Qi et al. (2023). *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!*
- Betley et al. (2025). *Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.*
- Souly et al. (2024). *A StrongREJECT for Empty Jailbreaks.*
- Röttger et al. (2024). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in LLMs.*
