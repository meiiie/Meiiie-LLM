---
name: deterministic-codebase-governance
description: Apply @poteto's 7-layer deterministic engineering ladder to push agent judgment out of prose rules and into executable code, types, static checks, tests, runtime invariants, and fast feedback loops. Use this skill whenever refactoring code, creating or hardening training/data pipelines, auditing repositories, writing or pruning AGENTS.md/rules, replacing fragile prose instructions with automated checks, adding differential/property/contract tests, or designing verifiable workflows so the codebase governs itself predictably and token-efficiently.
---

# Deterministic Codebase Governance (@poteto 7-Layer Ladder)

Core principle: **push agent judgment into determinism.** Every invariant enforced by the codebase itself (types, linters, tests, runtime contracts, CI gates) is cheaper, faster, more reliable, and more token-efficient than repeating prose rules in prompts or `AGENTS.md`. Reserve prose rules and skills strictly for the tiny sliver that no deterministic tool can decide, and verify even that sliver with evals.

## The 7-Layer Escalation Ladder

Whenever a bug, drift, or recurring mistake happens, fix it at the **lowest feasible layer** (1 -> 7), not by appending another sentence to `AGENTS.md`:

### 1. Codebase Shape (Make the right thing the easy thing)
- **Make illegal states unrepresentable:** Use typed dataclasses, enums, validated constructors (`__post_init__`), and refinement/boundary checks so bad configs fail immediately at construction time.
- **Deep modules, clear boundaries:** Keep public interfaces small and hide messy details inside cohesive modules.
- **AST codemods over find-and-replace:** For repo-wide mechanical changes, use AST-aware scripts (`ast`, `libcst`, `ruff --fix`) instead of regex/text replace.
- **Delete dead code and legacy APIs:** Agents imitate whatever patterns exist in the repo. Remove obsolete templates, stale identity strings (e.g., old model sizes), and unused scripts so agents cannot copy wrong patterns.

### 2. Static Analysis (Catch defects before execution)
- Enforce strict lint & formatting rules (`ruff check`, type checking) in automated tests.
- Add architecture, import-boundary, and hygiene checks (forbid duplicate skill trees, temp clutter, hardcoded secrets, oversized instruction files).
- Prune unused exports and dead helpers during refactors.

### 3. Testing (Verify behavior on real examples and edges)
- **Prefer integration and end-to-end tests** over brittle mock-heavy unit tests: test real pipelines (data build -> audit -> train step -> verifier reward) on tiny real inputs.
- **Differential testing:** Compare fast/optimized implementations against a simple reference implementation (e.g., KV-cache decode vs full-forward logprobs, Triton kernel vs PyTorch math, BF16 vs FP32).
- **Contract & golden tests:** Lock down data schemas, leak guards (0% overlap with held-out benchmarks), byte/anti-slop purity, and non-finite gradient failure contracts.
- **Property-based & fuzzing checks:** Assert invariants across randomized inputs (e.g., shard cursors are always disjoint `mod K`, loss masks never include prompt tokens, byte sanitizer is idempotent).
- **Mutation mindset:** Ask "if I deliberately broke this critical guard, would our test suite fail?" If not, strengthen the test.

### 4. Formal Methods (Prove properties on all inputs where stakes justify it)
- For high-stakes state machines, protocols, or numeric/scheduling contracts, apply design-by-contract preconditions/postconditions, SMT checks (Z3), or state-space model checking when example tests leave blind spots.

### 5. Runtime Verification (Verify what actually happens live)
- **Fail loud on broken invariants:** Assert finiteness (`torch.isfinite`), shape/cursor alignment, non-empty masks, and schema contracts at runtime before corrupting checkpoints or state.
- **Deterministic simulation & replay:** Test distributed coordination, retry, failover, and quorum logic against local deterministic mock servers before deploying to live GPUs.
- **Observability & canary gates:** Emit structured per-phase metrics (timing, counts, rejection reasons) and run real-output canaries before shipping.

### 6. The Feedback Loop (Make layers 1-5 usable by agents)
- Keep test + lint loops fast (a few seconds via `pytest` + `ruff`) and hermetic/reproducible so every change runs the gate before commit.
- Build real eval suites (deterministic verifiers first, held-out leak-free benchmarks second) to measure whether changes actually improve outcomes.

### 7. Agent Judgment (The tiny remaining sliver)
- Keep `AGENTS.md`, rules, and skills minimal: only include taste, product goals, budget permissions, and aesthetic judgment that tools cannot verify.
- Treat any new prose rule as a hypothesis: measure with an eval whether it improves outcomes; if it can be coded as a test in layers 1-6, move it down and delete the prose.

## Action Protocol When Applying This Skill

1. **Audit first:** Identify recurring failure modes or prose rules currently relying on memory/discipline.
2. **Demote to determinism:** For each failure mode, pick the lowest layer (shape/types -> static lint -> integration/differential/contract test -> runtime assertion).
3. **Delete trap code:** Remove stale patterns or hardcode-prone legacy defaults that mislead future edits.
4. **Wire into the fast gate:** Register new core modules in lint targets and run the full test suite (`py -m pytest tests/ -q` and `ruff check`) before finishing.
5. **Verify on real outputs:** Inspect actual generated data/samples directly to confirm the invariant catches real defects, not synthetic strawmen.
