# Set up LLMRoute for free

You don't need any paid subscription to use LLMRoute. This guide sets up:

1. **A local model** on your own computer with Ollama (free, private, works offline).
2. **Three free hosted tiers**: Groq, Google Gemini and OpenRouter's free models.
3. **Paid providers** (OpenAI, Anthropic), briefly, for when you need them later.

The steps are written for **Windows** (PowerShell). Mac and Linux commands are almost the
same; the differences are noted.

> **Free tiers change often.** Limits and model names below were checked in December 2026.
> Always confirm on the provider's own page, and use `llmroute remote-models` (step 5) to
> see the model ids that exist today.

| Provider | Cost | Card needed? | Rough free limits (Dec 2026) | Good for |
| --- | --- | --- | --- | --- |
| Ollama (local) | Free | No | Only your hardware | Private and everyday prompts |
| Groq | Free tier | No | ~30 requests/min, ~1,000/day per model | Very fast answers |
| Google Gemini | Free tier | No | Varies by model, roughly 10 requests/min on Flash; see your AI Studio limits page | Long documents, images |
| OpenRouter `:free` models | Free | No | 20 requests/min; 50/day, or 1,000/day after a one-time $10 top-up | Trying many open models |
| OpenAI, Anthropic | Pay per use | Yes | Pay per token | Top quality when you need it |

Sources: [Groq free tier](https://neuraplus-ai.github.io/blog/groq-api-free-limits.html),
[Gemini free tier](https://klymentiev.com/blog/gemini-api-free-tier),
[OpenRouter free models](https://openrouter.ai/collections/free-models),
[free API comparison](https://openrouter.ai/blog/tutorials/free-llm-apis-compared/).

**A word on privacy.** Free hosted tiers may keep or use your prompts (for example, to improve
their models); read each provider's terms. LLMRoute helps here: with the default settings,
prompts that contain secrets or personal data (API keys, emails, card numbers) are only ever
sent to local models.

---

## 1. Install LLMRoute

You need Python 3.10 or newer and git.

```powershell
winget install Python.Python.3.12 Git.Git      # skip if you already have them
git clone https://github.com/sakki221/LLMRoute.git
cd LLMRoute
py -m venv .venv
.venv\Scripts\Activate.ps1                     # Mac/Linux: source .venv/bin/activate
pip install -e .
llmroute --version
```

If PowerShell refuses to run `Activate.ps1`, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 2. Local model with Ollama (free, private)

1. Download and install Ollama from [ollama.com/download](https://ollama.com/download).
   It runs in the background and listens on `http://localhost:11434`.
2. Pull a model that fits your GPU. With an **RTX 4060 (8 GB of video memory)**:

   | Model | Download | Notes |
   | --- | --- | --- |
   | `qwen3:8b` | ~5 GB | Recommended. Good all-rounder that fits fully in 8 GB |
   | `gemma3:4b` | ~3 GB | Lighter and faster; can read images |
   | `llama3.1:8b` | ~5 GB | Popular, well-tested alternative |

   Models bigger than about 8 billion parameters (for example 14B) will spill out of the GPU
   into normal memory and get much slower.

   ```powershell
   ollama pull qwen3:8b
   ollama run qwen3:8b "Say hello in one sentence."
   ```
3. Check that LLMRoute sees it:

   ```powershell
   llmroute models
   ```

   You should see `ollama/qwen3:8b`. **That is already a working setup**: with no config file
   LLMRoute uses your local models.

## 3. Get free API keys

An API key is a password for programs. Treat it like one: never paste it into chat, code, or
a screenshot.

**Groq** (fast, free tier)
1. Go to [console.groq.com](https://console.groq.com) and sign in with Google or email.
2. Open **API Keys**, click **Create API Key**, give it a name, and copy it. It starts with
   `gsk_`. You only see it once.

**Google Gemini** (free tier)
1. Go to [aistudio.google.com](https://aistudio.google.com) and sign in with a Google account.
2. Click **Get API key**, then **Create API key**, and copy it.
3. Your exact free limits are on the AI Studio **rate limit** page.

**OpenRouter** (many free open models)
1. Go to [openrouter.ai](https://openrouter.ai) and sign in.
2. Open **Keys**, click **Create Key**, and copy it. It starts with `sk-or-`.
3. Models whose id ends in `:free` cost nothing. Without any credit you get 50 free requests
   a day.

## 4. Store the keys safely (keep them out of git)

LLMRoute reads keys from environment variables, or from a file called `.env` placed next to
your `router.yaml` (or in the folder you run `llmroute` from).

```powershell
Copy-Item .env.example .env
notepad .env
```

Paste each key after its `=` sign, with no spaces or quotes, and save:

```
GROQ_API_KEY=gsk_...
GEMINI_API_KEY=...
OPENROUTER_API_KEY=sk-or-...
```

Check that git will ignore the file (it is already in `.gitignore`):

```powershell
git check-ignore .env      # prints ".env" if it is ignored
git status                 # .env must NOT appear in the list
```

**Desktop app:** put `.env` in `%APPDATA%\LLMRoute\` (next to the app's `router.yaml`).
Type `%APPDATA%\LLMRoute` into the File Explorer address bar to open that folder.

Prefer real environment variables? This works too (open a new terminal afterwards):

```powershell
setx GROQ_API_KEY "gsk_..."
```

**If a key ever leaks** (committed to git, pasted somewhere public): delete it on the
provider's keys page straight away and create a new one. Removing it from git history is not
enough, because bots scan GitHub for keys within minutes.

Check what LLMRoute can see. This never prints the keys themselves:

```powershell
llmroute keys
```

## 5. Pick models and write `router.yaml`

Start from the ready-made free config:

```powershell
Copy-Item examples\router.free.yaml router.yaml
```

Model ids change, so check that the ones in the file still exist:

```powershell
llmroute remote-models groq
llmroute remote-models gemini
llmroute remote-models openrouter --free
```

Each line is printed ready to paste into `router.yaml` (for example
`groq/openai/gpt-oss-120b`). Replace any id that is no longer listed. The file explains each
setting; the key parts are:

- `prefer: local`: easy prompts stay on your laptop.
- `tiers`: which models handle simple, medium, complex and reasoning prompts.
- `fallback`: when a free tier says "too many requests", LLMRoute moves on to the next model
  automatically, so hitting a limit does not break your app.

## 6. Check every model works

```powershell
llmroute check
```

This sends each model one tiny request ("Reply with OK"), all at the same time, and prints
which ones answered. It costs nothing on free tiers. Typical fixes:

| `check` says | Fix |
| --- | --- |
| `no key: set GROQ_API_KEY in .env` | Paste the key into `.env` and save |
| `key rejected` | The key was copied wrong. Create a new one and paste it again |
| `model id not found` | Run `llmroute remote-models <provider>` and update the id in `router.yaml` |
| `rate limited right now` | Fine: wait a minute. LLMRoute handles this on its own during real use |

## 7. Try it

```powershell
llmroute explain "What is the capital of France?"
llmroute explain "Prove that the square root of 2 is irrational, step by step."
llmroute serve
```

`explain` shows which model a prompt would go to and why, without calling it. `serve` starts
the router on `http://127.0.0.1:4000/v1`. In a second terminal:

```powershell
$body = @{ model = "auto"; messages = @(@{ role = "user"; content = "Hello!" }) } | ConvertTo-Json -Depth 5
$r = Invoke-WebRequest -Uri http://127.0.0.1:4000/v1/chat/completions -Method Post `
     -ContentType "application/json" -Body $body
$r.Headers["X-Route-Model"]; $r.Headers["X-Route-Reason"]
($r.Content | ConvertFrom-Json).choices[0].message.content
```

Any app that speaks the OpenAI API can now use `http://127.0.0.1:4000/v1` as its base URL,
with the model name `auto`.

An honest note: the router lab ([docs/LAB.md](LAB.md)) found that the built-in difficulty
guess is no better than random at choosing between models. The `tiers` and `rules` you set
yourself are what really decide where prompts go, so set them to match how you use it.

## 8. Split a bigger job across your free models

```powershell
llmroute run "Compare SQLite and Postgres for a small side project and recommend one"
```

A planner model splits the job into steps. Steps that do not depend on each other run at the
same time, each on the model that fits it, spread over Groq, Gemini, OpenRouter and your GPU
so that no single free tier's per-minute limit holds everything up. If a provider says "too
many requests", that step moves to another provider. The dashboard (`llmroute serve`, then
the **Tasks** tab) shows the same thing step by step.

**Is it worth it? Measure it:**

```powershell
llmroute orch-eval --limit 4
```

This runs 4 tasks two ways, split across models and the whole task sent to your strongest
model, then has that model judge the two answers blind. `results\orchestration\summary.md`
shows the scores, the time for each approach, and how much time running steps side by side
saved. Splitting uses about 4 to 6 free requests per task instead of 1, so start with 4
tasks; Gemini Flash in particular allows only about 20 requests a day.

## 9. Paid providers (optional, later)

Both are pay-as-you-go: you add credit and pay per token. A **ChatGPT Plus or Claude Pro
subscription is not an API key** and cannot be used here.

- **OpenAI:** create a key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
  and add credit under Billing. Put it in `.env` as `OPENAI_API_KEY`.
- **Anthropic (Claude):** create a key in the [Claude Console](https://platform.claude.com)
  and add credit. Put it in `.env` as `ANTHROPIC_API_KEY`. LLMRoute talks to Claude through
  Anthropic's [OpenAI-compatible endpoint](https://platform.claude.com/docs/en/api/openai-sdk),
  which Anthropic describes as mainly for testing; some features (such as prompt caching) are
  only in its native API.

Then add the models, with their prices in USD per million tokens from the provider's pricing
page, so `prefer: cheapest` and the budget limit work:

```yaml
providers:
  - name: openai
  - name: anthropic
models:
  - id: openai/MODEL-ID-FROM-llmroute-remote-models
    cost_in: 0.0    # fill in from the pricing page
    cost_out: 0.0
    capability: 100
budget:
  max_cost_per_request_usd: 0.05   # a safety cap per request
```

Set a monthly spending limit in each provider's billing settings too.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `llmroute models` shows no Ollama models | Make sure the Ollama app is running (tray icon), then `ollama list` |
| `llmroute keys` says `missing` | Check `.env` is next to `router.yaml` (or in the current folder), the name is spelled exactly, and there are no spaces around `=` |
| HTTP 401 or 403 | The key is wrong or was deleted. Create a new one |
| HTTP 404 for a model | The model id changed. Run `llmroute remote-models <provider>` and update `router.yaml` |
| HTTP 429 | You hit a free limit. LLMRoute falls back to the next model; add more to `fallback` |
| Very slow local answers | The model is too big for your GPU. Try `gemma3:4b` |
