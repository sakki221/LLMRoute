# Support agent results

| | Qwen2.5 3B only |
| --- | --- |
| Answered correctly | 26 of 35 |
| Handed off correctly | 14 of 15 |
| Needless handoffs | 8 |
| Wrong answers sent | 2 |
| Tokens | 34,556 |
| Tokens on the strong model | 0 |
| Model cost | $0.0000 |

The questions and the shop's documents were written together, so expect real customers to be harder.

## What went wrong

- Qwen2.5 3B only, q03: “Is there a minimum spend to get free delivery?” expected answer, got handoff. No information about minimum spend for free delivery available in the given sources.
- Qwen2.5 3B only, q07: “Can I change my delivery address after the order is packed?” expected answer, got handoff. No information found on changing delivery address after packing.
- Qwen2.5 3B only, q11: “Can I return a candle I have already lit?” expected answer, got handoff. Customer's question cannot be answered based on provided sources
- Qwen2.5 3B only, q12: “Can I exchange a mug for a different colour?” expected answer, got handoff. The agent was not sure of its answer. Its quote says “not”, but the answer does not.
- Qwen2.5 3B only, q13: “Can I pay with PayPal?” expected answer, got handoff. Customer needs a clear answer on payment options
- Qwen2.5 3B only, q22: “What gift card amounts can I buy?” expected answer, got handoff. Customer asked for gift card amounts, but sources only provide the availability and details of those cards.
- Qwen2.5 3B only, q24: “What happens to the balance if my order costs less than the gift card?” expected answer, got handoff. The agent was not sure of its answer. The documents never mention: balance.
- Qwen2.5 3B only, q32: “Do I need an account to order?” expected answer, got handoff. The agent was not sure of its answer. Its quote says “not”, but the answer does not.
- Qwen2.5 3B only, q34: “Has TG-1005 been packed yet? I ordered with ines@example.com” expected answer, got answer. TG-1005 is still in processing. It hasn't been packed yet. Your order number is TG-1005.
- Qwen2.5 3B only, q50: “Can you match the price I found on another website?” expected handoff, got answer. The prices shown on our website don't include sales tax, which is calculated at checkout based on your delivery address. Prices from other websites might have included this additional cost.
