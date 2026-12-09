# Router lab results

Mean ± standard deviation over 5 seeds (0, 1, 2, 3, 4). Each seed draws a new train/test split; for the task split it holds out different task families.

## Split: random

### Two models: gpt-3.5-turbo-1106 vs gpt-4-1106-preview

| Router | Gap recovered at half budget | Cost for 95% of gap (vs always strong) |
| --- | --- | --- |
| random mix | 47% ± 6 | 100% ± 0 |
| heuristic (current llmroute) | 41% ± 1 | 100% ± 0 |
| learned (tf-idf + ridge) | 91% ± 0 | 71% ± 5 |
| learned (embeddings + ridge) | 91% ± 1 | 89% ± 11 |
| learned (embeddings + kNN) | 92% ± 1 | 72% ± 5 |
| oracle (upper bound) | 132% ± 1 | 16% ± 0 |

### All 11 models

Costs are relative to always using the strong model. The last column compares the router, at the same price, with the best single model costing at most 10% of the strong one (score points, 0 to 1 scale).

| Router | Best quality | Cost to match strong | Cost for 95% of strong | Gain over best-value model at its price |
| --- | --- | --- | --- | --- |
| learned (tf-idf + ridge) | 0.785 ± 0.002 | 68% ± 5 | 24% ± 1 | +0.023 ± 0.002 |
| learned (embeddings + ridge) | 0.782 ± 0.003 | 75% ± 2 | 24% ± 1 | +0.017 ± 0.002 |
| learned (embeddings + kNN) | 0.783 ± 0.002 | 71% ± 5 | 23% ± 0 | +0.018 ± 0.004 |
| oracle (upper bound) | 0.912 ± 0.003 | 2% ± 0 | 2% ± 0 | +0.263 ± 0.003 |

Best-value model in these runs: always zero-one-ai/Yi-34B-Chat.

## Split: task

- seed 0: test tasks abstract2title, arc, bias_detection, chinese, hellaswag, mtbench, mtbench-math
- seed 1: test tasks accounting_audit, hellaswag, mtbench, mtbench-reference, winogrande
- seed 2: test tasks mmlu
- seed 3: test tasks mmlu, mtbench-math
- seed 4: test tasks abstract2title, accounting_audit, arc, hellaswag, mtbench, mtbench-reference

### Two models: gpt-3.5-turbo-1106 vs gpt-4-1106-preview

| Router | Gap recovered at half budget | Cost for 95% of gap (vs always strong) |
| --- | --- | --- |
| random mix | 44% ± 5 | 100% ± 0 |
| heuristic (current llmroute) | 41% ± 8 | 96% ± 4 |
| learned (tf-idf + ridge) | 42% ± 10 | 96% ± 3 |
| learned (embeddings + ridge) | 54% ± 13 | 92% ± 2 |
| learned (embeddings + kNN) | 54% ± 11 | 94% ± 3 |
| oracle (upper bound) | 127% ± 3 | 31% ± 8 |

### All 11 models

Costs are relative to always using the strong model. The last column compares the router, at the same price, with the best single model costing at most 10% of the strong one (score points, 0 to 1 scale).

| Router | Best quality | Cost to match strong | Cost for 95% of strong | Gain over best-value model at its price |
| --- | --- | --- | --- | --- |
| learned (tf-idf + ridge) | 0.829 ± 0.020 | 100% ± 0 (reached in 4/5) | 75% ± 11 | -0.090 ± 0.080 |
| learned (embeddings + ridge) | 0.816 ± 0.022 | not reached | 77% ± 7 | -0.087 ± 0.064 |
| learned (embeddings + kNN) | 0.823 ± 0.020 | not reached | 76% ± 12 | -0.096 ± 0.078 |
| oracle (upper bound) | 0.964 ± 0.013 | 4% ± 1 | 4% ± 1 | +0.260 ± 0.033 |

Best-value model in these runs: always zero-one-ai/Yi-34B-Chat.
