# 0003. LangGraph for the agents, with a routing supervisor and a deterministic verifier

- Status: accepted (2026-12-16)
- Date: 2026-12-08
- Requirements: PRD §6 (F1 recommendations, F2 image input, F3 meal planning, F4 hard constraints, F7 deterministic verifier, F8 human-in-the-loop, F10 budgets), §7 (safety: zero constraint violations; bounded cost and latency)

## Context

Phase 5 puts agents in front of the MCP tools (ADR-0002). A diner's request may need a photo described, one dish found, or a meal of several courses planned under per-person calorie and price limits, and a proposal can come back wrong: a dish that breaks a diet, a meal over its cap, a recipe the menu can't vouch for. The agent therefore needs loops (send a proposal back, at most twice), a pause for the diner's approval that survives between HTTP requests, per-step tool permissions, and per-request budgets, all testable offline with scripted models.

**Evidence available.**
- The MCP tools already enforce constraints inside the server: search filters in SQL and re-checks every result, and a property test finds no violating dish over random constraint sets (ADR-0002). An agent can't make a tool return a violating dish; it can only combine dishes badly (a meal over its cap) or ignore a warning (an unverified recipe).
- The model reader measured under #183: an LLM reading of the diner's words is useful but makes mistakes in both directions (Groq 23/25, Gemini 25/25 held-out allergens, each with over-reads), so an LLM is never the last check.
- Free-tier models (ADR-0006): Groq p95 about 0.9 s a call, with daily caps; every extra model call per request costs quota, so routing and checking must not need more than they have to.
- The dependency is already in the lock: `langchain` brings `langgraph` 1.2 and its checkpointer, and Langfuse's LangChain callback traces it (Phase 1).

## Options

1. **LangGraph `StateGraph`** with explicit nodes and conditional edges; `interrupt()` and a checkpointer for human-in-the-loop; subgraphs for specialists. Full control of state, loops and budgets; deterministic nodes sit next to LLM nodes; the scripted fake model and an in-memory MCP session test every path. More code than a ready-made crew.
2. **CrewAI**: role-based agents and tasks. Quick to stand up, but control flow is the framework's: a deterministic gate between a proposal and the answer, a bounded repair loop and a resumable approval pause are hard to express and harder to test. Adds a second agent stack beside LangChain.
3. **AutoGen**: conversation between agents. Flexible, but state lives in the conversation, budgets are counted in turns, and the safety gate would be another agent rather than code. Same second-stack cost.
4. **No framework**: a hand-written loop. Smallest dependency, but checkpointing, interrupts and tracing would be rebuilt by hand.

And for the topology, within option 1:

- **(a) Supervisor + specialists** (architecture §6): a small structured-output router picks one step at a time; each specialist has its own tool allow-list.
- **(b) A single ReAct agent** with every read tool and the same verifier.

## Decision

Option 1, LangGraph, with topology (a) as the default and (b) built beside it as the baseline. Phase 6 measures both and ADR-0004 picks the default from the numbers.

The design, built as a skeleton in #194 (`food_concierge/agent/`):

- **`guard_input` → `load_context` → `supervisor` → `vision_agent` | `recommender` | `meal_planner` → `verify` → `confirm` → `respond` → `save_memory`.**
- **The supervisor routes, it doesn't answer.** It returns a validated `Route` (`recommender`, `meal_planner` or `respond`); a photo always goes to `vision_agent` first without asking the model, and the model can never send a request without a photo there. If no provider can route, the request goes to `recommender`: a search is always safe, because the verifier checks whatever it finds.
- **`verify` is code, not a model**, and the only way to an answer that names dishes. It re-reads every proposed dish over MCP (`get_dish`, `check_allergens`, `meal_totals`), rejects one that breaks the diet, egg, allergen or cap constraints, sends the proposal back with the rejected dishes excluded (at most 2 repairs), and routes dishes whose recipe can't be checked, or whose photo shows a possible allergen, to `confirm`.
- **`confirm` is an `interrupt()`**: approval answers; declining looks again without those dishes. The pause lives in the checkpointer, so it survives between requests (SQLite in item 3).
- **Least privilege at the tool gateway.** Every tool call goes through `ToolGateway`, which refuses a tool outside the step's allow-list before sending it and logs a security event. Only `vision_agent` (and the single agent) may send a photo out.
- **Budgets per request:** 8 tool calls, 4 supervisor hops, 2 repairs. Each ends in a fixed, safe reply, never an exception or an unverified answer. The verifier's own calls don't count, so a budget never skips the check.
- **Untrusted text is data.** The diner's words, photo descriptions and rejected-dish notes reach the router in marked blocks that it is told not to follow, with block markers in the text neutralised (engineering rules §2.6b, as in the structured-output repair turn).

### Defence against prompt injection (accepted with the decision, 2026-12-16)

The agent's defence is in its structure, so a model being fooled can't make the answer unsafe:

- **Untrusted text is quoted as data:** the diner's words, the photo description and rejected-dish notes reach a model only in marked blocks it is told not to follow, with block markers in the text neutralised.
- **Least privilege:** each step can call only its own tools; nothing the agent can call writes to the catalog.
- **`verify` is code:** whatever a model proposes, an answer names only dishes re-read and checked against the constraints over MCP.
- **Constraints only tighten:** the model reader's output is merged with the rule-based reading so it can add a limit but never lift one (#160). It runs for the agent graph only, through the `read_request` MCP tool (agent scope); plain search stays rule-based. What it adds beyond the rules and the caller is applied at once and confirmed at `confirm`; declining drops it (#198).
- **Memory is written only from what the diner states**, never from a model's reading or a tool's text (item 3).
- **Budgets and length caps** bound what an attack can spend.
- **A cheap first layer:** `guard_input` screens plain attempts (override the instructions, show the prompt, fake a chat role), requests to harm someone through food, and signs of self-harm, before any model call; the photo description is capped and dropped if it carries instructions (#198).

A local injection classifier, planned for Phase 5, moves to Phase 6: it is built only if the red-team suite shows attacks getting through these layers, and its TPR/FPR is measured there.

## Consequences

- Every path is testable offline: the skeleton's 26 tests run the real MCP server over the test catalog in memory, and a scripted tool session for the paths the catalog can't produce on demand (a violation, an unverified recipe, a photo).
- The safety property doesn't depend on a model: whatever a specialist proposes, an answer names only dishes `verify` checked. LLM specialists (ReAct subgraphs) can replace the skeleton's deterministic ones without changing that.
- One more direct dependency, `langgraph`, already pinned through `langchain`.
- Harder: a graph is more code than a crew, and LangGraph's state types are loose for mypy (nodes are typed through a small protocol).
- **Revisit** if Phase 6 shows the single agent matches the supervisor on success at lower latency and tokens (ADR-0004 then makes it the default, and this ADR's topology becomes the alternative); if LangGraph's interrupt or checkpoint APIs change incompatibly in 2.x; or if a budget proves too tight on real meal-planning scenarios.
