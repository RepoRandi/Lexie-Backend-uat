# User memory policy

This document is the human-readable contract for Lexie’s **typed memory** feature. Code defaults live in `shared/memory/policy.py`; extraction instructions for the model live in `shared/memory/instructions.py`.

## Memory types

| Type | Meaning | Typical scope | Default TTL (hint) |
|------|---------|---------------|--------------------|
| `preference` | Style and output preferences (length, tone, dialect, citations) | `global` | Long |
| `profile_fact` | Stable facts about the user or professional role | `global` | Long |
| `project_context` | Recurring work themes, client/matter context (not one-off tasks) | `global` or `project` | ~180 days |
| `issue_summary` | Short state of an ongoing thread (decided vs open) | `conversation` | ~30 days |
| `temporary_instruction` | One-off instruction for a single turn | `conversation` | ~1 day |

## Acceptance rules

- **Save** when the user states something they plausibly want reused later, including when blended with a task (“As a Singapore counsel, summarise this NDA…”).
- **Do not save** secrets: passwords, API keys, tokens, private keys, long opaque secrets.
- **Avoid** storing verbatim confidential third-party data; prefer a short paraphrase the user would recognise.
- **Do not treat** a single imperative task (“Fix paragraph 2”) as durable memory unless it reflects a standing preference.

## Rejection (deterministic)

The backend runs `shared/memory/acceptance.py` before emitting a memory chunk to the client. Candidates may be rejected for emptiness, excessive length, or sensitive patterns.

## Retrieval

- Memories are sent from the client as structured objects (or legacy plain strings).
- **Conversation-scoped** memories are filtered server-side so only items whose `conversation_id` matches the active thread are injected into the prompt.

## Merge and deduplication

- The client should avoid saving near-duplicate lines (normalised text match).
- Users can edit or delete entries in **Profile → Memory Bank**.

## Issue summaries and long threads

When message preparation **truncates** older turns, a short system hint is appended so the model may emit `issue_summary` memories for that thread, preserving continuity without keeping full history in context.
