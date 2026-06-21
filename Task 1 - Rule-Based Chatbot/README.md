# Project 1 — Rule-Based AI Chatbot 🤖

**DecodeLabs Industrial Training Kit | Batch 2026**

## Goal
Create a simple **rule-based chatbot** that responds to predefined user inputs
using pure **control flow and logic** — no machine learning yet.

## Project 1 Specification (The Logic Skeleton)
| Requirement | How it's done |
|-------------|---------------|
| **Input Loop** | Continuous `while True:` cycle (the "heartbeat") |
| **Sanitization** | `raw_input.lower().strip()` — handles case & whitespace |
| **Knowledge Base** | A **dictionary** with 5+ intents (greeting, time, date, help, about, thanks, weather…) |
| **Fallback** | A default response for unknown inputs via `dict.get(key, default)` |
| **Exit Strategy** | Clean `break` on `bye` / `exit` / `quit` |

## Why a Dictionary instead of an if-elif ladder?
- **if-elif ladder** → `O(n)` linear scan, high technical debt (the *anti-pattern*).
- **dictionary / hash map** → `O(1)` instant lookup, no matter how many rules.
- `responses.get(user_input, default)` → lookup **+** fallback in one atomic step.

## How to Run
```bash
python chatbot.py
```

## Example
```
You: hello
DecodeBot: Hi there! 👋 I'm DecodeBot. How can I help you today?
You: what time is it
DecodeBot: The current time is 07:56 PM. ⏰
You: bye
DecodeBot: Goodbye! 👋 Thanks for chatting.
```

## Extend It
- Add more intents to `KNOWLEDGE_BASE`.
- Give the bot a unique personality.
- Add nested conditions for smarter, context-aware replies.
