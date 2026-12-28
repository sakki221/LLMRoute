# llmroute

An open source router that sends each request to the best model for the job: a local model
already on your machine (Ollama, LM Studio, llama.cpp) or a hosted model on your own API key.

Point any OpenAI-compatible app at `http://localhost:4000/v1`, use the model name `auto`, and
llmroute picks where the request goes. Every answer tells you which model was used and why.

> **Status: early development (v0.1 dev).** The core router and dashboard work and are tested.
> The **router lab** measures how well routing strategies work. See [docs/LAB.md](docs/LAB.md)
> and [docs/PLAN.md](docs/PLAN.md).

## Tasks: split a job across models

Give llmroute a bigger job and it works like a small team:

1. A **planner** model splits the job into 2 to 5 steps and says which steps depend on which.
2. The **router** picks a model for every step: quick steps go to free local models, hard
   reasoning goes to a strong hosted model, and private steps never leave your computer.
3. Steps that do not wait on each other **run at the same time**, spread over providers
   (for example Groq, Gemini, OpenRouter and your own GPU) so that free tiers' per-minute
   limits are used side by side. A "too many requests" answer moves the step to another
   provider, or waits briefly when every provider is busy.
4. A **merger** model joins the step results into one answer.

The dashboard's **Tasks** page follows a run live, as a step-by-step log: which model took
each step and why, how long it took, what it cost, and how much stayed on your computer.

![A finished task in the dashboard](docs/img/task-graph.png)

Try it without any models or keys:

```bash
llmroute demo                       # dashboard with stand-in models at http://127.0.0.1:4000/
llmroute run --demo "Compare SQLite and Postgres for a side project"
llmroute check                      # with your keys: test every model with one tiny request
llmroute run "your task"            # the real thing, with the models in your settings
```

**Is splitting worth it?** `llmroute orch-eval` runs a task set both ways (split and routed,
or the whole task sent to your strongest model) and has a judge model score the two answers
blind. Real numbers need your own free keys (see [docs/FREE_SETUP.md](docs/FREE_SETUP.md)).
Expect splitting to add the planner and merger calls on top, so it only pays off when the
steps it moves to free local models are big enough to cover that.

## Support agent: answers it can back up, or a person

A customer support agent for a sample shop, built on the router. It answers from the shop's
documents and shows its source. When it can't back up an answer, a person gets the whole
conversation in the dashboard's **Inbox**, along with the reason.

![The support chat, with how the last reply was made](docs/img/support-chat.png)

A small model goes first. Plain code checks that its quotes and numbers are really in the
documents. If not, a stronger model tries, and then a person. Refund limits also live in code,
so no message can talk the agent past them.

```bash
llmroute demo                  # then open Support chat (stand-in models, no keys)
llmroute support-eval          # 50 test questions, small model first vs strong model only
```

To use another business, point `support.docs` at a folder of its Markdown documents. How it
works, how it was measured and what it can't do: [docs/SUPPORT.md](docs/SUPPORT.md).

## Router lab: does routing pay off?

`llmroute lab` replays 36,497 RouterBench prompts that 11 models have already answered, and
measures each routing strategy's cost and quality offline, over 5 seeds. Headline results:

- The current keyword heuristic is **no better than random** mixing.
- Small learned routers (TF-IDF or sentence embeddings, with ridge or nearest neighbours)
  reach **95% of GPT-4's quality at about 22% of its cost** on familiar kinds of prompts.
- On **task types they never saw**, they do worse than simply always using the best cheap
  model (Yi-34B). A familiarity check spots ~70% of those prompts, but falling back to "the
  best model on training data" only helps on 3 of 5 seeds. Details in
  [docs/LAB.md](docs/LAB.md).

![Cost vs quality](results/pareto_random.png)

## Why

- **Local first.** Easy questions stay on your machine and cost nothing.
- **Private by default for sensitive text.** Secrets and personal data are never sent to a
  hosted model. If no local model can serve the request, you get an error, not a silent leak.
- **Explainable.** `X-Route-Reason` on every response, plus `llmroute explain "your prompt"`.
- **Your keys, your plans.** Bring API keys. See the note on subscriptions below.

## Desktop app (Windows)

Download `LLMRoute.exe` from the latest successful run of the **Build Windows app** workflow
(Actions tab, then Artifacts) or from a release, and double-click it. It opens a dashboard window
and runs the router on `http://127.0.0.1:4000/v1` while the window is open. Close the window to quit.

- Your settings live in `%APPDATA%\LLMRoute\router.yaml`, with a log next to it.
- The dashboard shows models, recent decisions with reasons, and a **Try a prompt** page.
- Hosted API keys are read from Windows environment variables (for example `OPENAI_API_KEY`).
  Entering keys inside the app is planned.
- The app is not code-signed yet, so Windows SmartScreen may warn on first run.

## Quick start

**No paid subscription needed.** [docs/FREE_SETUP.md](docs/FREE_SETUP.md) walks through a $0
setup step by step: a local model with Ollama, plus free API keys from Groq, Google Gemini and
OpenRouter, with a ready-to-copy config in [examples/router.free.yaml](examples/router.free.yaml).


```bash
pip install -e .            # from a clone of this repo
ollama pull llama3.1:8b     # or any local model you like
llmroute models             # see what was discovered
llmroute explain "What is the capital of France?"
llmroute serve              # http://127.0.0.1:4000/v1
```

```bash
curl http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello!"}]}' -i
# look for X-Route-Model and X-Route-Reason in the response headers
```

With no config file, llmroute discovers local models and uses them. To add hosted models,
copy `router.example.yaml` (or `examples/router.free.yaml`) to `router.yaml`, declare the
models you want, and put the keys in a `.env` file next to it (see `.env.example`).
`llmroute keys` shows which keys are set, and `llmroute remote-models <provider>` lists the
model ids a provider offers.

## Virtual models

| Model name     | Meaning                                  |
| -------------- | ---------------------------------------- |
| `auto`         | Use your configured preference           |
| `auto-fast`    | Prefer the quickest healthy model        |
| `auto-best`    | Prefer the strongest model               |
| `auto-cheap`   | Prefer the lowest cost                   |
| `auto-private` | Local models only                        |

Any real model id (such as `ollama/llama3.1:8b`) bypasses routing.

Per-request controls: `X-Route-Privacy: local-only`, `X-Route-Prefer: cheapest|fastest|best|local`,
`X-Route-Max-Cost: 0.02` (USD), or a `route` object in the body.

## How a model is chosen

1. **Filter.** Drop models that cannot serve the request: context too small, no vision for an
   image, no tool support, recently failing, over budget, or hosted when the request is private.
2. **Judge difficulty** from cheap signals (length, code, reasoning words, multi-step asks):
   `simple`, `medium`, `complex` or `reasoning`. No model is called for this.
3. **Pick** using your rules, then your tier mapping, then automatic ranking by preference.
   Fallbacks are appended, and tried in order if a model errors or is too slow.

The difficulty weights are first guesses. The router lab shows they do no better than random
on RouterBench, so a learned router is the planned replacement.

## Limits you should know about

- **Fallback happens before the first token.** Once a streamed answer has started, it cannot
  switch models.
- **Subscriptions are not API keys.** Consumer plans such as ChatGPT Plus or Claude Pro cannot
  be used from third-party tools under their terms, so llmroute only supports API access.
- **Other websites are refused.** Without `server.api_key_env`, llmroute only answers programs and
  pages on this computer. Allow a browser app you trust with `server.allowed_origins`.
- **The spending cap is per model call**, and needs prices: with a cap set, hosted models without
  `cost_in` and `cost_out` are skipped.
- **Local capability data is guessed from model names.** Declare a model in config to override.
- Only `/v1/chat/completions` and `/v1/models` exist so far.

## API

`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `GET /router/models`,
`GET /router/decisions`, `GET /router/stats`, `GET /router/config`, `POST /router/explain`,
`POST /router/tasks`, `GET /router/tasks`, `GET /router/tasks/{id}`, and
`GET /router/tasks/{id}/events` (server-sent events while a task runs). The support agent adds
`POST /support/messages`, `GET /support/conversations` and more ([docs/SUPPORT.md](docs/SUPPORT.md)).
The decision log is a local SQLite file and never stores prompt text. Support conversations are
stored, in `support.db` next to it.

## Development

```bash
uv venv && . .venv/bin/activate
uv pip install -e ".[dev]"
pytest
ruff check .
```

## License

Apache-2.0. See [LICENSE](LICENSE).
