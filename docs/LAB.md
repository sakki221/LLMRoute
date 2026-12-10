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
| learned (... + fallback) | Wraps a learned router. If a prompt is unlike the training prompts (its 10 nearest neighbours are less similar than for 95% of ordinary validation prompts), ignore the prediction and use the best single model for the current budget, judged on training data | Can a router notice it is out of its depth, and play safe? |
| oracle | Looks at the true scores and picks the cheapest model that gets it right | Upper bound: the best any router could do |

Every router with a knob (threshold, share *p*, or price *lam*) is swept, which draws a
cost vs quality curve. Up and to the left is better.

Routers are compared on the *envelope* of their settings: any two settings can be mixed by
sending each prompt to one or the other at random, which reaches every point on the line
between them. So "quality at a budget" reads off that envelope. This treats every router
the same way and does not punish a router whose settings happen to be far apart in cost.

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
always-GPT-4 costs. 0% is the cheap model's quality and 100% is the strong model's. Random
mixing gets about 50% by definition.

| Router | Random split | Held-out task types |
| --- | --- | --- |
| random mix | 51% ± 0 | 51% ± 1 |
| heuristic (current llmroute) | 52% ± 1 | 51% ± 2 |
| learned (tf-idf + ridge) | **93% ± 0** | 58% ± 8 |
| learned (embeddings + ridge) | **93% ± 0** | 60% ± 8 |
| learned (embeddings + kNN) | **93% ± 1** | 60% ± 9 |
| learned (tf-idf + ridge + fallback) | **93% ± 0** | 53% ± 2 |
| learned (embeddings + kNN + fallback) | **93% ± 1** | 53% ± 2 |
| oracle | 132% ± 1 | 127% ± 3 |

(The oracle passes 100% because the cheap model is sometimes right where the strong one is
wrong.)

**All 11 models.** Always-GPT-4 is the best single model. The best *value* single model is
Yi-34B: a score of about 0.64 to 0.76 (depending on the test set) at 6-8% of GPT-4's cost.

| Router | Random split: cost for 95% of GPT-4's score | Random split: vs Yi-34B at Yi's price | Held-out tasks: cost for 95% | Held-out tasks: vs Yi-34B at Yi's price |
| --- | --- | --- | --- | --- |
| learned (tf-idf + ridge) | **22% ± 1** | +0.026 | 67% ± 10 | -0.085 ± 0.073 |
| learned (embeddings + ridge) | **21% ± 1** | +0.025 | 73% ± 8 | -0.086 ± 0.063 |
| learned (embeddings + kNN) | **21% ± 1** | +0.027 | 72% ± 10 | -0.089 ± 0.073 |
| learned (tf-idf + ridge + fallback) | 22% ± 1 | +0.026 | 75% ± 7 | -0.086 ± 0.107 |
| learned (embeddings + kNN + fallback) | 21% ± 1 | +0.027 | 76% ± 7 | -0.088 ± 0.111 |
| oracle | 2% ± 0 | +0.264 | 3% ± 0 | +0.260 |

**Fallback, seed by seed** (held-out tasks, kNN router vs Yi-34B at Yi's price, score points):

| Seed | Held-out tasks | Without fallback | With fallback |
| --- | --- | --- | --- |
| 0 | ARC, HellaSwag, MT-Bench, Chinese, others | -0.152 | **-0.015** |
| 1 | HellaSwag, Winogrande, MT-Bench, others | -0.146 | -0.207 |
| 2 | MMLU | -0.010 | **-0.003** |
| 3 | MMLU, MT-Bench math | -0.010 | **-0.004** |
| 4 | ARC, HellaSwag, MT-Bench, others | -0.126 | -0.212 |

## What this says, plainly

1. **The current heuristic is no better than random**, on both splits and across seeds.
   Keyword rules do not know what is actually hard for a model.
2. **Learned routers work well when prompts look like their training data.** All of them
   reach 95% of GPT-4's quality for about 21-22% of its cost, recover ~93% of the GPT-3.5 to
   GPT-4 gap at half price, and beat the best cheap model at its own price. On familiar
   prompts the choice of features barely matters.
3. **On unseen task types they mostly fail.** They do a little better than random in the
   two-model setting (58-60% vs 51%), and embeddings are only slightly ahead of word counts.
   With all 11 models, every learned router is worse than simply always using Yi-34B.
4. **Noticing unfamiliar prompts works; knowing what to do instead is the hard part.** The
   familiarity check flags ~70% of prompts from unseen tasks and only 4% of ordinary ones,
   and it costs nothing on familiar prompts. But the fallback picks "the best model on the
   training data", and that is only right when the new tasks behave like the old ones. On 3
   of 5 seeds it nearly closes the gap to Yi-34B. On seeds 1 and 4 it makes things worse:
   on those training sets Yi-34B never looks like the best model for any budget (Mixtral and
   GPT-3.5 do), so the fallback never picks it, even though it is the best choice on the
   held-out tasks. On average it does not help.
5. **Why:** every learned router here learns "which kind of task is this, and who is good at
   it". On a new kind of task there is nothing to look up, and training averages are a weak
   stand-in.
6. **There is a lot of room left.** The oracle reaches GPT-4's quality for 2-4% of the cost,
   so cheap correct answers exist; the hard part is predicting when.

**Practical takeaway:** if your traffic looks like your training data, a small learned
router saves about 4/5 of the cost at 95% of the quality. If it doesn't, first check whether
a single strong, cheap model already does the job, because that is a hard baseline to beat.

## Limits to keep in mind

- Five seeds. On the task split each seed holds out different families (one seed holds out
  only MMLU), which is why its spread is wide. More seeds would tighten the estimates.
- Embeddings use only the first 256 tokens of each prompt, to keep CPU time reasonable.
- The models and prices are from late 2023. The method carries over; the exact numbers do
  not describe today's models.
- Scores come from each benchmark's own grader (exact match for multiple choice, tests for
  code, a GPT-4 judge for MT-Bench), so "quality" means different things per task.

## Next steps

- Collect a small amount of labelled data from the new tasks and measure how quickly the
  router recovers (few-shot adaptation), instead of relying on training averages.
- Calibrated "will the cheap model get this right?" classifiers (RouteLLM style).
- Re-run on a newer benchmark such as LLMRouterBench with current models.
- Plug the best learned router back into `llmroute serve` as `prefer: learned`, with the
  familiarity check deciding when to fall back.
