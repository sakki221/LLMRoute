# Router lab

**Question:** does routing each prompt to a different model actually save money without
losing quality, compared with always using the strongest model?

The lab answers that offline, for $0, using [RouterBench](https://arxiv.org/abs/2403.12031):
36,497 prompts from standard benchmarks (MMLU, GSM8K, HellaSwag, ARC, Winogrande, MBPP,
MT-Bench and more), where every one of 11 models has already answered every prompt, and
each answer has a score (0 to 1) and a cost in USD. A router is judged by looking up the
score and cost of the model it picked. No model is called.

```bash
pip install -e ".[lab]"
llmroute lab            # downloads ~100 MB once, embeds prompts once (~40 min on 4 CPUs,
                        # then cached), then runs 5 seeds in ~8 minutes
llmroute lab --no-embeddings --seeds 1   # quick run, about a minute
```

## Routers compared

| Router | What it does | Why it is here |
| --- | --- | --- |
| always *model* | Every prompt to one model | The "no routing" baseline |
| random mix | A random share *p* of prompts to the strong model | Any real router must beat a coin flip |
| heuristic | llmroute's current difficulty score (keywords, length, code), over a threshold goes to the strong model | Is the shipped router any good? |
| learned (tf-idf + ridge) | TF-IDF words of the prompt, one ridge regression per model predicting its score, cost predicted from length. Pick the best `predicted score - lam x predicted cost` | Can a small, cheap model learn when the big model is needed? |
| learned (embeddings + ridge) | Same, but the prompt is turned into a sentence embedding (bge-small, 384 numbers that capture meaning rather than exact words) | Do features based on meaning generalise better than word counts? |
| learned (embeddings + kNN) | Find the most similar training prompts by embedding; a model's predicted score is its average on those neighbours | The simplest learned router to explain, and a common choice in papers |
| oracle | Looks at the true scores and picks the cheapest model that gets it right | Upper bound: the best any router could do |

Every router with a knob (threshold, share *p*, or price *lam*) is swept, which draws a
cost vs quality curve. Up and to the left is better.

## Two tests, on purpose

- **Random split.** 30% of prompts held out at random. Train and test contain the same kinds
  of tasks. This is the easy test most blog posts report.
- **Held-out task types.** Whole task families (here: ARC, HellaSwag, MT-Bench, Chinese tasks
  and a few others) are kept out of training. The router meets kinds of prompts it has never
  seen, which is what happens in a real product.

Every hyperparameter (ridge strength, number of neighbours *k*) is chosen on a validation
slice of the training data. The test set is never used for tuning. Every experiment runs
over 5 seeds; each seed draws a new split, and for the task split it holds out different
task families, so the spread is large there on purpose.

## Results (mean ± standard deviation over 5 seeds)

Charts show seed 0. Full tables: [results/summary.md](../results/summary.md).

![Random split](../results/pareto_random.png)
![Held-out tasks](../results/pareto_task.png)

**Two models (GPT-3.5 Turbo vs GPT-4 Turbo).** "Gap recovered" means how much of the quality
difference between the cheap and strong model a router wins back while spending half of what
always-GPT-4 costs. 0% is the cheap model's quality and 100% is the strong model's.

| Router | Random split | Held-out task types |
| --- | --- | --- |
| random mix | 47% ± 6 | 44% ± 5 |
| heuristic (current llmroute) | 41% ± 1 | 41% ± 8 |
| learned (tf-idf + ridge) | **91% ± 0** | 42% ± 10 |
| learned (embeddings + ridge) | **91% ± 1** | 54% ± 13 |
| learned (embeddings + kNN) | **92% ± 1** | 54% ± 11 |
| oracle | 132% ± 1 | 127% ± 3 |

(The oracle passes 100% because the cheap model is sometimes right where the strong one is
wrong.)

**All 11 models.** Always-GPT-4 is the best single model. The best *value* single model is
Yi-34B: a score of about 0.64 to 0.76 (depending on the test set) at 6-8% of GPT-4's cost.

| Router | Random split: cost for 95% of GPT-4's score | Random split: vs Yi-34B at Yi's price | Held-out tasks: cost for 95% | Held-out tasks: vs Yi-34B at Yi's price |
| --- | --- | --- | --- | --- |
| learned (tf-idf + ridge) | **24% ± 1** | +0.023 | 75% ± 11 | -0.090 |
| learned (embeddings + ridge) | **24% ± 1** | +0.017 | 77% ± 7 | -0.087 |
| learned (embeddings + kNN) | **23% ± 0** | +0.018 | 76% ± 12 | -0.096 |
| oracle | 2% ± 0 | +0.263 | 4% ± 1 | +0.260 |

## What this says, plainly

1. **The current heuristic is no better than random**, on both splits and across seeds.
   Keyword rules do not know what is actually hard for a model.
2. **Learned routers work well when prompts look like their training data.** All three reach
   95% of GPT-4's quality for about a quarter of its cost, and recover ~91% of the
   GPT-3.5 to GPT-4 gap at half price. On familiar prompts the choice of features barely
   matters.
3. **On unseen task types they mostly fail.** TF-IDF falls to random level. Embeddings help a
   little in the two-model setting (54% vs 42-44%), but the spread across seeds is large and
   overlaps, so that is a hint, not a result. With all 11 models, every learned router is
   *worse* than simply always using Yi-34B at the same price.
4. **Why:** the routers mostly learn "which benchmark is this, and who is good at it". On a
   new kind of task, their predictions fall back to training averages, which is a worse
   guess than "use the model that is good at most things".
5. **There is a lot of room left.** The oracle reaches GPT-4's quality for 2-4% of the cost,
   so cheap correct answers exist; the hard part is predicting when.

## Limits to keep in mind

- Five seeds. On the task split each seed holds out different families (one seed holds out
  only MMLU), which is why its spread is wide. More seeds would tighten the estimates.
- Embeddings use only the first 256 tokens of each prompt, to keep CPU time reasonable.
- The models and prices are from late 2023. The method carries over; the exact numbers do
  not describe today's models.
- Scores come from each benchmark's own grader (exact match for multiple choice, tests for
  code, a GPT-4 judge for MT-Bench), so "quality" means different things per task.

## Next steps

- Make the routers fail safe on unfamiliar prompts: when a prompt is far from anything in
  training (low nearest-neighbour similarity), fall back to the best-value model instead of
  trusting the prediction. The lab can measure whether that closes the gap to Yi-34B.
- Calibrated "will the cheap model get this right?" classifiers (RouteLLM style).
- Plug the best learned router back into `llmroute serve` as `prefer: learned`.
