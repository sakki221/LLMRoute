# Support agent

A customer support agent for a sample shop, "Tidepool Goods". It answers what it can back up
and passes the rest to a person. Everything runs on your computer except calls to hosted models.

```bash
llmroute demo      # stand-in models, no keys: open Support chat and Inbox
llmroute serve     # your own models
```

## What happens to a message

```text
customer message
  1. safety rules      injury, fraud, legal action or "a person please": straight to a person
  2. orders            order numbers are looked up in code; the email must match the order
  3. search            the shop's most relevant sections (keyword search, BM25)
  4. small model       answers with exact quotes, or uses a tool
  5. check in code     are the quotes real, do the numbers match, any sign it misread them?
       no              the model gets one chance to correct itself
       still no        a stronger model tries, checked the same way
       still no        a person, with the whole conversation and the reason
```

The dashboard shows these steps next to every reply. A person answers from the **Inbox**. The
agent stays quiet until they hand the conversation back.

## Why it is built this way

| Choice | Reason |
| --- | --- |
| Checks are code, not another model | They cost nothing, behave the same every time, and you can test them. |
| Small model first | Most questions are easy. The check decides when to pay for more, not a guess about difficulty. The [router lab](LAB.md) showed such guesses do no better than random. |
| Refund rules in code | $50 limit, 30 days, once per order, and a "yes" from the customer. No wording can talk a model past them. |
| Personal details become labels | Emails, phone numbers, cards and keys are replaced before a model sees a message, and put back in the reply. Cards and keys are not stored either. |
| Keyword search | About 40 sections do not need a vector database. |
| SQLite, no queue | One process handles this load. Conversations survive a restart. |

## Use your own business

Point the settings at your files and restart:

```yaml
support:
  shop: My Shop
  docs: ./my-shop/docs           # Markdown files; each "## heading" is one topic
  orders: ./my-shop/orders.json  # same fields as src/llmroute/support/shop/orders.json
  refund_limit_usd: 50
```

Write "a person on our team" in any section that must always go to a person.

## Measuring it

`llmroute support-eval` asks the 50 questions in
[examples/support_questions.jsonl](../examples/support_questions.jsonl) twice: small model
first, then strong model only. 35 have an answer and 15 should reach a person. Grading is plain
code. Watch **wrong answers sent** most closely: a needless handoff costs time, a wrong answer
costs trust.

**First result with a real model** (Qwen2.5 3B, 4-bit, on a CPU, with no stronger model behind it):

| | Small model alone |
| --- | --- |
| Answered correctly | 26 of 35 |
| Sent to a person correctly | 14 of 15 |
| Needless handoffs | 8 |
| Wrong answers sent | 2 |

This is a deliberately hard setting: normally the 8 needless handoffs would go to a stronger model
first. Earlier versions of the checks sent 6 and 8 wrong answers on the same questions. One of the
2 left is a right answer that cited the wrong source.

Read it with care. The checks, and the accepted wordings for a few questions, were improved after
looking at these same 50 questions, so new questions will do worse. After the last fix, only the
six questions it affects were asked again. Every reply is in
[results/support/qwen2.5-3b.md](../results/support/qwen2.5-3b.md) and the JSON next to it.

**Not measured yet:** the small model with a strong hosted model behind it, and how much that saves
compared with the strong model alone. That needs API keys: `llmroute support-eval`.

## Limits

- The checks catch made-up facts and numbers. They can miss a twisted meaning, such as a real
  quote next to a wrong conclusion.
- Names and street addresses are not recognised as personal details.
- Refunds are recorded in the local database. No payment provider is connected.
- An email address and order number are enough to see an order. A real shop needs sign-in.
- The customer chat and the inbox share one dashboard with no separate logins, so this is a demo
  for one computer, not something to put on the internet.
- English only.
