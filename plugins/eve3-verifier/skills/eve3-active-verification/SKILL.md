---
name: eve3-active-verification
description: Use EVE-3's active falsification, sandboxed verification, and reusable pattern crystallization tools whenever requirements are ambiguous, competing implementations must be compared, or verified helper logic should be saved for reuse.
---

# EVE-3 Active Verification Workflow

Treat the host Agent as **System 1** (proposing candidate implementations and talking to the user) and the `eve3-verifier` MCP tools as **System 2 + System 3** (deterministic verification, Bayesian active disambiguation, and persistent knowledge crystallization).

## When to Call Each Tool

1. **Ambiguous Specification → `eve3_distinguish`**
   - Before guessing an edge case (empty lists, negative numbers, ties, whitespace, null/zero), draft 2–3 plausible pure Python candidate functions that all match the examples given so far.
   - Call `eve3_distinguish(candidates=[...], examples=[...], domain="python_pure")`.
   - If `status == "distinguished"`, present the single minimal `best_probe_input` and the differing `candidate_outputs` to the user and ask which output is expected.

2. **Safe Verification & Error-Feedback Repair → `eve3_verify`**
   - Run candidate code against test cases with `eve3_verify(code=..., examples=[...], domain="python_pure")`.
   - All executions run in a hard-isolated subprocess with AST whitelist checks and hard wall-clock timeouts.
   - Use the structured `failures` and `error_message` to iteratively repair bugs.

3. **Deterministic Rule Synthesis → `eve3_synthesize`**
   - For simple integer/list transformation rules specified by examples, call `eve3_synthesize(examples=[...], domain="dsl")`.
   - If `status == "ambiguous"`, confirm the returned `distinguishing_probe` with the user.

4. **Cross-Session Reuse → `eve3_recall` & `eve3_crystallize`**
   - Before writing a recurring helper or rule, call `eve3_recall(query=..., top_k=5)` to reuse verified patterns from the local SQLite library.
   - After a clean, reusable helper or DSL rule passes verification, call `eve3_crystallize(programs=[...], task_family=..., domain=...)` so future sessions benefit.

## Guardrails

- Keep `python_pure` candidates self-contained (single `def` function or `lambda`, no imports, no file/network I/O).
- Respect timeouts; never retry an infinite-loop candidate unchanged.
- Never claim a program is verified unless `eve3_verify` returns `passed: true` (or the user confirms the distinguishing probe).

