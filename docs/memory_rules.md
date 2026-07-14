# Memory Rules

FinDoc Copilot uses long-term memory only for compact user-scoped facts and preferences.

Rules:
- Memory is scoped by authenticated `user_id`.
- Memory must never be shared across users.
- Chat session history remains separate from long-term memory.
- Document-grounded answers still rely on retrieved PDF evidence as the primary answer path.
- Memory may personalize answers or resolve user preferences, but it must not be used as evidence for financial figures from uploaded PDFs.
- Memory writes are conservative: explicit "remember..." requests and clear user preference/company/currency/fiscal-year statements are eligible.
- Memory lookup or write failures fail open. Chat should continue without memory.
- Memory storage uses local Redis-backed storage with an in-process fallback.
