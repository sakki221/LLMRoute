# Router lab results

Mean ± standard deviation over 5 seeds (0, 1, 2, 3, 4). Each seed draws a new train/test split; for the task split it holds out different task families.

## Split: random

Fallback routers marked 4% of test prompts as unfamiliar on average (range 4-4%).

### Two models: gpt-3.5-turbo-1106 vs gpt-4-1106-preview

| Router | Gap recovered at half budget | Cost for 95% of gap (vs always strong) |
| --- | --- | --- |
| random mix | 51% ± 0 | 95% ± 0 |
| heuristic (current llmroute) | 52% ± 1 | 95% ± 0 |
| learned (tf-idf + ridge) | 93% ± 0 | 66% ± 2 |
| learned (embeddings + ridge) | 93% ± 0 | 69% ± 2 |
| learned (embeddings + kNN) | 93% ± 1 | 66% ± 5 |
| learned (tf-idf + ridge + fallback) | 93% ± 0 | 66% ± 2 |
| learned (embeddings + kNN + fallback) | 93% ± 1 | 65% ± 4 |
| oracle (upper bound) | 132% ± 1 | 14% ± 0 |

### All 11 models

Costs are relative to always using the strong model. The last column compares the router, at the same price, with the best single model costing at most 10% of the strong one (score points, 0 to 1 scale).

| Router | Best quality | Cost to match strong | Cost for 95% of strong | Gain over best-value model at its price |
| --- | --- | --- | --- | --- |
| learned (tf-idf + ridge) | 0.785 ± 0.002 | 64% ± 5 | 22% ± 1 | +0.026 ± 0.002 |
| learned (embeddings + ridge) | 0.782 ± 0.003 | 72% ± 3 | 21% ± 1 | +0.025 ± 0.002 |
| learned (embeddings + kNN) | 0.783 ± 0.002 | 68% ± 5 | 21% ± 1 | +0.027 ± 0.002 |
| learned (tf-idf + ridge + fallback) | 0.785 ± 0.002 | 64% ± 5 | 22% ± 1 | +0.026 ± 0.002 |
| learned (embeddings + kNN + fallback) | 0.783 ± 0.002 | 67% ± 5 | 21% ± 1 | +0.027 ± 0.002 |
| oracle (upper bound) | 0.912 ± 0.003 | 2% ± 0 | 2% ± 0 | +0.264 ± 0.003 |

Best-value model in these runs: always zero-one-ai/Yi-34B-Chat.

## Split: task

Fallback routers marked 70% of test prompts as unfamiliar on average (range 66-76%).

- seed 0: test tasks abstract2title, arc, bias_detection, chinese, hellaswag, mtbench, mtbench-math
- seed 1: test tasks accounting_audit, hellaswag, mtbench, mtbench-reference, winogrande
- seed 2: test tasks mmlu
- seed 3: test tasks mmlu, mtbench-math
- seed 4: test tasks abstract2title, accounting_audit, arc, hellaswag, mtbench, mtbench-reference

### Two models: gpt-3.5-turbo-1106 vs gpt-4-1106-preview

| Router | Gap recovered at half budget | Cost for 95% of gap (vs always strong) |
| --- | --- | --- |
| random mix | 51% ± 1 | 95% ± 0 |
| heuristic (current llmroute) | 51% ± 2 | 94% ± 2 |
| learned (tf-idf + ridge) | 58% ± 8 | 91% ± 3 |
| learned (embeddings + ridge) | 60% ± 8 | 91% ± 2 |
| learned (embeddings + kNN) | 60% ± 9 | 92% ± 3 |
| learned (tf-idf + ridge + fallback) | 53% ± 2 | 94% ± 1 |
| learned (embeddings + kNN + fallback) | 53% ± 2 | 93% ± 1 |
| oracle (upper bound) | 127% ± 3 | 25% ± 4 |

### All 11 models

Costs are relative to always using the strong model. The last column compares the router, at the same price, with the best single model costing at most 10% of the strong one (score points, 0 to 1 scale).

| Router | Best quality | Cost to match strong | Cost for 95% of strong | Gain over best-value model at its price |
| --- | --- | --- | --- | --- |
| learned (tf-idf + ridge) | 0.829 ± 0.020 | 100% ± 0 (reached in 4/5) | 67% ± 10 | -0.085 ± 0.073 |
| learned (embeddings + ridge) | 0.816 ± 0.022 | not reached | 73% ± 8 | -0.086 ± 0.063 |
| learned (embeddings + kNN) | 0.823 ± 0.020 | not reached | 72% ± 10 | -0.089 ± 0.073 |
| learned (tf-idf + ridge + fallback) | 0.829 ± 0.020 | 100% ± 0 (reached in 4/5) | 75% ± 7 | -0.086 ± 0.107 |
| learned (embeddings + kNN + fallback) | 0.827 ± 0.020 | not reached | 76% ± 7 | -0.088 ± 0.111 |
| oracle (upper bound) | 0.964 ± 0.013 | 4% ± 1 | 3% ± 0 | +0.260 ± 0.034 |

Best-value model in these runs: always zero-one-ai/Yi-34B-Chat.
