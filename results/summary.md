# Router lab results

## Split: random (train 25547, test 10950)

Test tasks: all (random 30%)

### Two models: gpt-3.5-turbo-1106 vs gpt-4-1106-preview

| Router | Gap recovered at half budget | Cost for 95% of gap (vs always strong) |
| --- | --- | --- |
| random mix | 40% | 100% |
| heuristic (current llmroute) | 41% | 100% |
| learned (tf-idf + ridge) | 91% | 67% |
| oracle (upper bound) | 132% | 17% |

### All 11 models

Best single model: always gpt-4-1106-preview. Single models on the cost/quality frontier: always mistralai/mistral-7b-chat, always WizardLM/WizardLM-13B-V1.2, always mistralai/mixtral-8x7b-chat, always zero-one-ai/Yi-34B-Chat, always gpt-4-1106-preview.

| Router | Best quality | Its cost (vs always strong) | Cost to match strong | Cost for 95% of strong |
| --- | --- | --- | --- | --- |
| learned (tf-idf + ridge) | 0.782 | 83% | 61% | 24% |
| oracle (upper bound) | 0.912 | 7% | 2% | 2% |

## Split: task (train 23600, test 12897)

Test tasks: ['abstract2title', 'arc', 'bias_detection', 'chinese', 'hellaswag', 'mtbench', 'mtbench-math']

### Two models: gpt-3.5-turbo-1106 vs gpt-4-1106-preview

| Router | Gap recovered at half budget | Cost for 95% of gap (vs always strong) |
| --- | --- | --- |
| random mix | 40% | 100% |
| heuristic (current llmroute) | 48% | 91% |
| learned (tf-idf + ridge) | 44% | 98% |
| oracle (upper bound) | 125% | 33% |

### All 11 models

Best single model: always gpt-4-1106-preview. Single models on the cost/quality frontier: always mistralai/mistral-7b-chat, always WizardLM/WizardLM-13B-V1.2, always mistralai/mixtral-8x7b-chat, always zero-one-ai/Yi-34B-Chat, always gpt-4-1106-preview.

| Router | Best quality | Its cost (vs always strong) | Cost to match strong | Cost for 95% of strong |
| --- | --- | --- | --- | --- |
| learned (tf-idf + ridge) | 0.824 | 100% | 100% | 81% |
| oracle (upper bound) | 0.952 | 8% | 4% | 4% |
