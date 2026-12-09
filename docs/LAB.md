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
llmroute lab            # downloads ~100 MB once, writes results/ in about a minute
```

## Routers compared

| Router | What it does | Why it is here |
| --- | --- | --- |
| always *model* | Every prompt to one model | The "no routing" baseline |
| random mix | A random share *p* of prompts to the strong model | Any real router must beat a coin flip |
| heuristic | llmroute's current difficulty score (keywords, length, code), over a threshold goes to the strong model | Is the shipped router any good? |
| learned | TF-IDF words of the prompt, one ridge regression per model predicting its score, cost predicted from length. Pick the best `predicted score - lam x predicted cost` | Can a small, cheap model learn when the big model is needed? |
| oracle | Looks at the true scores and picks the cheapest model that gets it right | Upper bound: the best any router could do |

Every router with a knob (threshold, share *p*, or price *lam*) is swept, which draws a
cost vs quality curve. Up and to the left is better.

## Two tests, on purpose

- **Random split.** 30% of prompts held out at random. Train and test contain the same kinds
  of tasks. This is the easy test most blog posts report.
- **Held-out task types.** Whole task families (here: ARC, HellaSwag, MT-Bench, Chinese tasks
  and a few others) are kept out of training. The router meets kinds of prompts it has never
  seen, which is what happens in a real product.

The ridge strength is chosen on a validation slice of the training data. The test set is
never used for tuning.

## Results (seed 0)

![Random split](../results/pareto_random.png)
![Held-out tasks](../results/pareto_task.png)

**Two models (GPT-3.5 Turbo vs GPT-4 Turbo).** "Gap recovered" means how much of the quality
difference between the cheap and strong model a router wins back. 0% is the cheap model's
quality and 100% is the strong model's.

| Router | Random split: gap recovered at half the strong model's cost | Held-out tasks: same |
| --- | --- | --- |
| random mix | 40% | 40% |
| heuristic (current llmroute) | 41% | 48% |
| learned | **91%** | 44% |
| oracle | 132% | 125% |

(The oracle passes 100% because the cheap model is sometimes right where the strong one is
wrong.)

**All 11 models.** Always-GPT-4 is the best single model (score 0.778 on the random split).

| Router | Random split: cost to reach 95% of GPT-4's score | Cost to match GPT-4 | Held-out tasks: cost for 95% |
| --- | --- | --- | --- |
| learned | **24% of GPT-4's cost** | 61% | 81% |
| oracle | 2% | 2% | 4% |

## What this says, plainly

1. **The current heuristic is no better than random.** On the random split it recovers 41%
   of the gap at half budget, random mixing gets 40%. Keyword rules do not know what is
   actually hard for a model.
2. **A small learned router works when the prompts look like its training data.** It reaches
   95% of GPT-4's quality for about a quarter of the cost, and matches GPT-4 for 61%.
3. **It does not transfer to new kinds of tasks.** On held-out task types it falls back to
   random-level. TF-IDF mostly learns "which benchmark is this?" and which model is good at
   that benchmark, so it has nothing to go on for an unseen one. On that split a plain
   "always Yi-34B" (score 0.705 at 7% of GPT-4's cost) beats every router setting near
   that price.
4. **There is a lot of room left.** The oracle reaches GPT-4's quality for 2-4% of the cost,
   so the problem is prediction, not a lack of good cheap answers.

## Limits to keep in mind

- One seed. Held-out task families change with the seed, so these numbers will move.
  Repeating over several seeds with error bars is the next step.
- The models and prices are from late 2023. The method carries over; the exact numbers do
  not describe today's models.
- Scores come from each benchmark's own grader (exact match for multiple choice, tests for
  code, a GPT-4 judge for MT-Bench), so "quality" means different things per task.

## Next steps

- Several seeds, with mean and spread for every headline number.
- Better text features: sentence embeddings, and a kNN router (find similar past prompts and
  use how each model did on them).
- Calibrated "will the cheap model get this right?" classifiers (RouteLLM style).
- Plug the best learned router back into `llmroute serve` as `prefer: learned`.
