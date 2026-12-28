# Plan

The full first-version plan (goals, architecture, routing strategies, milestones, risks and a
survey of existing routers) lives in the project's planning doc, written 2026-12-05.

## Status against the plan

| Milestone | State |
| --- | --- |
| M0 Skeleton, license, CI | Done |
| M1 Registry and local discovery (Ollama, LM Studio, llama.cpp) | Done |
| M2 Router v0: filters, tiers, rules, reasons, decision log | Done |
| M3 Reliability: fallbacks, health, budgets, privacy enforcement | Done (timeouts are basic) |
| M4 Evaluation harness (labelled prompts, replay) | Router lab on RouterBench: baselines, heuristic, learned router, oracle, embedding, kNN and fallback routers, two splits, 5 seeds ([LAB.md](LAB.md)). Done |
| M5 Public v0.1: docs, Docker, demo | Not started |
| Dashboard UI (overview, models, activity, try a prompt, settings) | Done |
| Windows app (.exe built by GitHub Actions) | Built in CI; not yet tested on Windows by a person |
| Support agent for a sample shop: chat, checks, refunds, inbox, 50-question evaluation ([SUPPORT.md](SUPPORT.md)) | Done, measured with one small local model; hosted models still to measure |
| Support agent for any business: upload documents in the dashboard | Next |
| Voice for the support agent | After that |
| `/v1/embeddings`, `/v1/responses`, Anthropic-format input | Not started |

## Known gaps

- The keyword difficulty score performs at random level in the router lab; replace it with a learned router.
- Hosted models must be declared in config; they are not auto-listed.
- Local tool-calling and vision support are guessed from model names.
