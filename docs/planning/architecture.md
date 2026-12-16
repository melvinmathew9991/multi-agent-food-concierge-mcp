# Architecture — Multi-Agent Food Concierge (MCP)

> Living document. *How* the system is built. Requirements: `prd.md`. Rules: `engineering-rules.md`. Revision 3 (2026-09-24): multi-agent supervisor, A2A, reranker + Qdrant, Prefect, guardrails/access control, Responsible AI (§14–17).

---

## 1. Decisions at a glance

| Concern | Decision | Why (business / portfolio) |
|---|---|---|
| Orchestration | **LangGraph** supervisor + specialist subgraphs | Multi-step meal planning needs routing, loops, checkpoints and human-in-the-loop interrupts; LangGraph is the most requested agent framework. CrewAI/AutoGen rejected (ADR): less control over state and interrupts. |
| Agent interop | **A2A** (`a2a-sdk`): Agent Card + task API | MCP = agent↔tool; A2A = agent↔agent. Lets other agents delegate meal planning. |
| Workflow orchestration | **Prefect** (OSS, local) + GitHub Actions schedule | Ingestion → index → eval → report as observable, retryable flows. Temporal/Airflow rejected (ADR): durable long-running workflows and cluster ops are unnecessary here. |
| Tool protocol | **MCP** (official Python SDK), stdio + Streamable HTTP | Tools become reusable by any MCP client (Claude Desktop, Cursor, other agents), not locked inside one app |
| Safety | Constraints enforced **in tools and a deterministic verifier node** | 20/50 unlabelled + 14/50 description-only allergens; an LLM can't be the safety layer |
| Hosted LLM | **Groq** (primary) → **Gemini** (fallback), both free tiers via OpenAI-compatible endpoints (ADR-0006). User photos: **Groq `qwen/qwen3.8-27b` only**, no fallback (ADR-0007) | $0, fast, resilient to one quota running out; a photo never reaches Gemini's free tier, which may use inputs |
| Local LLM | **Ollama** (llama3.1:8b chat, Qwen2.5-VL 7B for catalog photo descriptions) | Free development, offline evaluation, LLM-as-judge |
| Bedrock | `langchain-aws` provider, **stub-tested only**, off by default | Shows AWS integration without spend |
| Embeddings | **fastembed** `BAAI/bge-small-en-v1.5` (ONNX, 384-d) in-process | $0, no torch, same model in dev, CI and prod, so indexes never mismatch |
| Vector search | FAISS `IndexIDMap2(IndexFlatIP)` + **BM25** + hybrid RRF + **cross-encoder reranker**; **Qdrant** (in memory, loaded from the saved vectors) as a benchmarked alternative backend | FAISS is in the brief; the lexical baseline is required by the audit; the reranker and Qdrant are adopted only on evidence |
| Metadata / state | SQLite (catalog, allergens, LangGraph checkpoints, preference store, cache) | Zero-cost, file-based, rebuildable |
| LLMOps | **Langfuse** (free Hobby cloud for the demo; self-host via Docker locally) | Traces, prompt registry, datasets, experiments, scores; durable storage off the ephemeral host |
| Guardrails | Structural defences (spotlighting, allow-lists, deterministic verifier, tighten-only constraint reading) + pattern screens; local injection classifier and content-safety model only if Phase 6 red-teaming needs them (ADR-0003) | Defence in depth; nothing safety-critical depends on the LLM |
| Access control | Scoped bearer tokens (`public` / `agent` / `admin`) on MCP, A2A and API; per-agent tool allow-lists | Least privilege for tools and agents |
| Serving | FastAPI (SSE streaming) + Streamlit client | Typed API; thin UI |
| Hosting | **Hugging Face Spaces** (Docker: API + MCP) + **Streamlit Community Cloud** (UI) | Free, no card |
| CI/CD | GitHub Actions: lint, tests, security scans, eval gates, deploy to HF Space | Free for public repos |

## 2. System context

```mermaid
flowchart LR
  U[Diner] --> UI[Streamlit UI]
  EXT[Claude Desktop / Cursor / other MCP clients] -->|MCP stdio or Streamable HTTP + scoped token| MCP
  PEER[Other AI agents] -->|A2A tasks + scoped token| A2A[A2A server]
  UI -->|HTTPS + SSE| API[FastAPI]
  A2A --> AG
  API --> AG[LangGraph supervisor + specialists]
  API --> SR[/v1/search - no LLM/]
  AG -->|MCP client| MCP[MCP server: tools / resources / prompts]
  AG --> LLM[LLM router: Groq → Gemini → Ollama/Bedrock*]
  MCP --> SVC[Domain services: retrieval, allergens, nutrition, vision]
  SR --> SVC
  SVC --> DB[(SQLite catalog)]
  SVC --> VEC[(FAISS + BM25 + manifest)]
  SVC --> EMB[fastembed]
  AG --> CK[(Checkpointer + preference store)]
  API -. OTel spans .-> LF[Langfuse]
  AG -. traces, scores .-> LF
  PF[Prefect flows: ingest / index / evaluate / report] --> DB & VEC
  PF -. results .-> LF
```
`*` Ollama is local only; Bedrock is off by default and stub-tested.

**Layering rule:** domain services (pure Python, no LLM framework imports) ← MCP server (protocol adapter) ← agent (MCP client). The agent never imports domain services directly. Everything it does goes through MCP, which keeps the protocol real and the tools reusable. [ADR-0002](../adr/0002-mcp-first-layering.md) records the decision; `tests/unit/test_layering.py` enforces it from the imports.

## 3. Offline ingestion pipeline

`python -m food_concierge.flows build` — idempotent (each step skips when its output matches its inputs' hash), manifest-bound. Built in Phase 2: `ingestion/` (loader, taxonomy, normalize, allergens, photos, build), `storage/catalog_db.py`, `storage/indexes.py`, `flows/`.

1. **Load and validate** `data/raw/menu.csv` and `data/raw/attributions.csv` (pydantic row schemas; report every bad row; every image must have a licence record).
2. **Normalise:**
   - `serves` → `serves_min/max`.
   - `cuisine` → cuisine + category (`Pizza`, `Fast Food`, `Sandwiches`, `Vegan` are categories).
   - Diet: `vegan`, `vegetarian` (lacto-ovo), `non_vegetarian`, plus an `contains_egg` flag that drives the `eggless` filter.
   - Nutrition consistency check (Atwater 4P+4C+9F; > 25% deviation → ingestion warning).
3. **Allergens (EU-14 ∪ US Big-9)** from three sources, each tag stored with `source` and `level`:
   - `label`: parsed `dietary_warnings` → level `contains`.
   - `lexicon`: ingredient terms (`flour|bread|bun|croutons|tortilla|soy sauce → gluten`, `cheese|cream|butter|ghee|yogurt → milk`, `crab|shrimp → crustaceans`, `almond|cashew → tree_nuts`…) → `contains`.
   - `vision`: allergen terms found in the image description → `may_contain`. Shown as a warning, never filtered on (ADR-0007). Terms the description denies ("no visible nuts") are skipped; ingredient terms never are (#54).
   - Hard filters exclude a dish when an excluded allergen is in `contains`, or when the dish is unverified (unless the caller includes unverified dishes). The safety gate checks recall of `contains` against the ground truth.
   - Opaque ingredients (`vegan dressing`, `plant-based patty`, `spices`, `spring roll wrappers`) → `unverified = 1`.
   - The lexicon is closed-world (#139): every word of an ingredient must belong to an allergen, `neutral` or `opaque` term. The build fails on a word it doesn't know and names it; tagged anywhere else, such a dish is `unverified`.
   - Diet fails closed too (#169). Search filters diet on the declared label, so the build checks the label twice: against a list of meat, fish and egg words in the ingredients, and against the dish's own `contains` tags. Fish, crustaceans or molluscs in a vegetarian or vegan dish, milk or eggs in a vegan one, or eggs in one marked `contains_egg: no` fail the build. Photo-only tags aren't checked.
4. **Descriptions:** `scripts/ops/describe_photos.py` runs the local Ollama vision model (`qwen2.5vl:7b`, $0) on new or changed photos only, sent at 1024 px without metadata. Two variants per photo: **name-free** (the tagger's vision source, and the stand-in for a user's photo in Phase 3, audit #7) and **named** (for comparison). Cached by image sha256 and prompt version in the tracked `data/processed/image_descriptions.jsonl`, which is part of `data_sha256`; the build reads only the cache.
5. **Thumbnails:** WebP ≤ 480 px (RGBA → RGB) for UI and MCP image resources.
6. **Document text (semantic only):** dish name + description + cuisine + category + ingredients + diet (`DOC_TEXT_VERSION` 1). Numbers stay in SQL (audit #14).
7. **Indexes:** fastembed vectors → `vectors.npy` (pickling disabled) + `item_ids.json` + FAISS (`IndexIDMap2(IndexFlatIP)`, ids = row positions); BM25 over the same text; `manifest.json` {embedder, dim, n_items, data_sha256, doc_text_version, created_at, file hashes}. Qdrant is rebuilt in memory at load from `vectors.npy`: its on-disk local mode persists points with pickle (rules §1).
8. **Duplicates:** the same dish at several restaurants is grouped by `dish_key` so results de-duplicate (audit #13).

## 4. Domain services (`food_concierge/services/`)

Pure functions and classes, no LLM framework imports; the single source of business logic.

| Service | Responsibility | Complexity |
|---|---|---|
| `catalog` | SQLite reads: one dish in full or several as summaries (prices in rupees); `candidate_ids(constraints)` | Indexed SQL, O(log N + \|C\|) |
| `retrieval` | `VectorStore` protocol with FAISS and Qdrant backends; BM25; hybrid RRF; optional cross-encoder rerank of top-20; de-duplication. Hard filters are decided once in SQL (`candidate_ids`); each backend only restricts its search to those ids (FAISS id selector, Qdrant id filter, BM25 mask) | O(\|C\|·d) exact; HNSW behind the same interface beyond ~10⁵ items |
| `allergens` | Tag lookup; `check(dish_ids, allergens)` → contains / may_contain / unverified, `clear` only when none applies; reads the tags search filters on | O(k) |
| `nutrition` | `meal_totals(dish_ids, diners)`: kcal and macros (the menu's per-serving estimates times each dish's servings) for the whole order and each diner's share, as min–max ranges when a dish serves 1–2; rupees for the order and per person; servings, and notes when they don't fit the diners; a repeated dish counts twice | O(k) exact arithmetic |
| `constraints` | Parse loose input (unknown terms refused), merge (allergens: union; caps: min; diet: strictest; cuisine: latest) and **check** a proposal: every per-dish rule broken (the same verdict as `candidate_ids`, tested), meal caps (`meal_max_kcal` per person, against the most a share may hold; `meal_budget_inr` for the whole order), photo-only allergens as warnings. `constraints_in_text` reads what a request avoids from its words ("peanut-free", "no dairy", "allergic to cashews", "vegan"; never a wish such as "peanut chikki"; a list stops at the dish wished for, #172), and price and calorie caps stated with their unit as per-dish caps; search merges it into the arguments, which only tightens. Grounding and numeric-claim checks are the P5 verifier's | O(k) |
| `vision` | Validate image (Pillow), downscale to `vision_image_px` (the catalog's 1,024), re-encode, describe via the vision model with the name-free prompt (Groq `qwen/qwen3.8-27b`; on failure ask the user to describe the dish in words), cache the description by sha256 for `cache_ttl_hours` | 1 LLM call (~1,900 tokens), cached |

## 5. MCP server (`food_concierge/mcp_server/`)

Built with the official `mcp` Python SDK (2.x `MCPServer`, the 1.x `FastMCP`); `python -m food_concierge.mcp_server` runs it on stdio. Transports: **stdio** (Claude Desktop, MCP Inspector) and **Streamable HTTP** mounted at `/mcp` in the FastAPI app.

**Tools** (typed input/output schemas; read-only; idempotent; constraints enforced inside):

| Tool | Input → Output |
|---|---|
| `search_dishes` | query (≤ `max_query_chars`), diet?, eggless?, exclude_allergens[] (plain words: "dairy", "nuts"), max_kcal?, max_price_inr?, cuisines[]?, include_unverified?, exclude_ids[], k≤10 → ranked `DishSummary[]`; filtered in SQL, then every result re-checked against the constraints (a violating dish is dropped and logged, never returned); constraints the query states in words (allergens, diet, price and calorie caps with their unit) are added as a backstop and named in the result's `note`, with what the menu doesn't record (not applied: onion, halal, spice level, sugar…) and allergens mentioned but not read (#142, #172); each dish carries its `score`, and `weak_match` (with a note) flags a best match that is weak: the dense list's best cosine under the embedding model's measured cut-off (0.55 for bge-small), whichever stack ranks the dishes (#174), and no query word on the menu |
| `find_similar` | dish_id, same constraints, k → `DishSummary[]`, never the same dish at another restaurant |
| `get_dish` | dish_id → `DishDetail` (nutrition, ingredients, allergen tags with source/level/evidence, restaurant, the photo's credit, original URL and SHA-256) |
| `check_allergens` | dish_ids[], allergens[] → per dish {contains[], may_contain[], unverified, clear, evidence[]} |
| `meal_totals` | dish_ids[], diners (1–20, default 1) → {order_min, order_max, per_person_min, per_person_max: {kcal, protein_g, carbs_g, fat_g}; price_inr, price_inr_per_person; serves_min, serves_max; notes[]} |
| `describe_image` | image (base64, ≤ 5 MB) → dish description (uses the vision model; rate-limited) |
| `read_request` | text → {rules, model, not_recorded}: the rule-based reading search applies, and a model's reading by meaning (null when no model answers); agent scope, used by `load_context` (A15, #198) |

**Resources:** `menu://catalog` (compact list), `menu://dishes/{id}` (JSON), `menu://dishes/{id}/image` (WebP, from the committed thumbnails in `data/photos/`), `menu://policy/allergens` (taxonomy, the words each allergen answers to, levels, disclaimer).
**Prompts:** `plan_meal(constraints)`, `find_similar_dish(description)`.
**Errors:** domain errors are returned as tool results with `isError=true` and a safe message, so the agent can recover; anything unexpected reaches the client only as "Error executing tool <name>", with the traceback logged. Resource errors are protocol errors (unknown dish: invalid params).
**Security:** read-only tools; input size limits; HTTP transport rate-limited per caller, for all anonymous callers together and globally, an anonymous caller known by the address its trusted proxy recorded (§8); no filesystem or network side effects. OAuth 2.1 (per the MCP auth spec) is backlog.
**Testing:** in-memory client–server sessions (no network); schema snapshot tests; MCP Inspector for manual checks; a Claude Desktop config example in `docs/mcp.md`.

## 6. Agents (`food_concierge/agent/`) — LangGraph supervisor + specialists

```mermaid
stateDiagram-v2
  [*] --> guard_input
  guard_input --> respond: blocked / unsafe / off-topic
  guard_input --> load_context
  load_context --> supervisor
  supervisor --> vision_agent: image attached
  supervisor --> recommender: single dish / similar / compare
  supervisor --> meal_planner: multi-course plan
  vision_agent --> supervisor: dish description
  recommender --> verify: proposal
  meal_planner --> verify: proposal
  verify --> supervisor: violations (≤2 repairs)
  verify --> confirm: unverified allergens / relaxed limits
  confirm --> respond: approve (interrupt/resume)
  confirm --> supervisor: decline
  verify --> respond: ok
  respond --> save_memory
  save_memory --> [*]
```

| Node / agent | Kind | Tools (allow-list, via MCP) | Notes |
|---|---|---|---|
| `guard_input` | deterministic | none | size limits, injection and content-safety pattern screens (`agent/guards.py`); off-topic requests go to the supervisor's `respond` route |
| `load_context` | deterministic | `read_request` | what the model reads beyond the rules is applied (tighten-only) and confirmed at `confirm` (A15); load thread state, recall stated preferences (semantic), summarise/trim long threads |
| `supervisor` | LLM router | none | structured `Route` output (Pydantic); routes to one specialist at a time; bounded hops |
| `vision_agent` | LLM (vision) | `describe_image` | the only agent allowed to use the vision tool |
| `recommender` | ReAct subgraph | `search_dishes`, `find_similar`, `get_dish` | ends with a structured `Proposal` |
| `meal_planner` | ReAct subgraph | `search_dishes`, `get_dish`, `check_allergens`, `meal_totals` | plans courses under limits; ends with a `Proposal` |
| `verify` | **deterministic** | calls services via MCP | constraints, totals, grounding, numeric-claim checks; the safety gate |
| `confirm` | `interrupt()` | none | human-in-the-loop |
| `respond` | LLM (or template) | none | writes the answer from verified facts only |
| `save_memory` | deterministic | none | persists explicitly stated preferences |

- **Least privilege:** each specialist is bound only to its allow-listed tools. A call outside the list is rejected and logged as a security event.
- **Budgets:** ≤ 8 tool calls and ≤ 4 supervisor hops per request; ≤ 2 repair loops; the LangGraph recursion limit as a backstop.
- **Memory:**
  - *Short-term:* SQLite checkpointer keyed by `thread_id`.
  - *Long-term:* LangGraph store namespace `("prefs", user_id)` with fastembed-indexed items for semantic recall.
  - *Contextual:* summarisation node when a thread exceeds a token budget, plus `trim_messages` on every turn.
- **Model router:** `ChatOpenAI(base_url=…)` for Groq / Gemini / Ollama with `.with_fallbacks`; `ChatBedrockConverse` behind the paid flag. Model choice is configurable per node (e.g. a small model for the supervisor).
- **Ablation:** a `single_agent` graph (one ReAct agent with all read tools and the same verifier) is kept for the Phase 6 comparison. The default is whichever wins on success at acceptable latency and tokens.

## 7. LLMOps

| Capability | Implementation |
|---|---|
| Tracing | Langfuse (SDK is OpenTelemetry-based) via LangChain callback + manual spans for API, MCP tool handlers and verifier; `trace_id` returned in every API response |
| Metadata on traces | prompt version, model, provider, fallback used, tool calls, step count, verifier result, user feedback |
| Token and "shadow cost" | Tokens from provider usage; shadow cost = tokens × a reference paid price table (config), to show what production would cost |
| Prompt registry | Prompts live in `food_concierge/prompts/*.yaml` (source of truth, reviewed in PRs); `scripts/sync_prompts.py` pushes versions to Langfuse; runtime reads the local copy (no network dependency) |
| Datasets | `eval/datasets/*.yaml` and `*.jsonl` versioned in git, mirrored to Langfuse datasets (retrieval: one item per query, since P3) |
| Experiments | Retrieval (P3): the Prefect `evaluate` flow (`python -m food_concierge.flows evaluate`) runs every candidate configuration and writes `eval/results/retrieval_<date>_<split>.json`, which includes a run record (git SHA, lock and data hashes, fingerprints, models, prompt versions, seeds, machine). It mirrors one Langfuse experiment run per candidate when keys are set. Agent experiments follow the same pattern in P6 |
| Retrieval eval | nDCG@3, Success@3, Hit@k, Recall@k and MRR (known-item and described queries, on the target dish without grades since #141; image queries), Violation@3 against the ground truth. Candidates: the original approach re-implemented (C0, cached Groq verdicts), BM25, dense (FAISS, with and without the query prefix; Qdrant), hybrid RRF, and hybrid with cross-encoder rerank at depths 10 and 20, each with and without `dish_key` de-duplication. Paired bootstrap CIs. The code is in `food_concierge/evaluation/` and runs every candidate through `SearchService`, the path the MCP tools and the API serve (query-read constraints, the safety re-check, the weak-match signal), with cached models (#140); the plan is `phases.md` Phase 3, and the results are in `docs/evaluation.md` |
| Agent eval | task success, constraint violations (target 0), tool-selection accuracy vs expected tools, steps, repair loops, latency; trajectory assertions |
| LLM-as-judge | Local Ollama judge for helpfulness/faithfulness of explanations; **calibrated on ~40 human-labelled examples (Cohen's κ reported)** before use |
| CI gates | (1) offline tests; (2) **retrieval gate** (`scripts/eval/retrieval_gate.py`, live since P3) from committed embedding and rerank caches, which fails if nDCG@3 drops > 0.02, any violation appears, a known-item or described query loses its target dish from the top 3 (unless the baseline accepts the miss), a real query would be called a weak match, the SQL filter lets through a dish the safety re-check drops, or a cache is stale; the nightly checks the caches against fresh models and reproduces the committed results; (3) agent scenario tests with a scripted fake LLM (trajectory + verifier behaviour); (4) the server image (`image`, required): built and smoke-tested, also with no network, whenever a PR changes what it is built from. `pip-audit` runs on both locks in every PR and nightly; Dependabot alerts and security updates are on. Live-model evals are run manually and results committed. |
| Online monitoring | Langfuse dashboards: latency, error and fallback rate, tokens, feedback scores; weekly review noted in `docs/runbook.md` |
| Guardrails | Input classifiers, spotlighting, tool access control, output verifier: see §16. Red-team attack success rate is tracked as an eval metric. |

## 8. API (FastAPI)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/ready` | Liveness; catalog + index + manifest consistent (built at start-up, so a running server is ready) |
| POST | `/v1/agent/runs` | Start/continue a conversation (`thread_id`, message, optional image); **SSE stream** of tokens, tool events, interrupt requests, final answer; returns `trace_id` |
| POST | `/v1/agent/runs/{thread_id}/resume` | Resume after an interrupt (approve/decline) |
| POST | `/v1/search` | Retrieval-only (no LLM): the `search_dishes` arguments as JSON, the same `SearchService` and safety re-check |
| GET | `/v1/dishes/{id}`, `/static/thumbs/{file}` | Detail, thumbnails |
| POST | `/v1/feedback` | `{trace_id, score, comment?}` → Langfuse score |
| * | `/mcp` | MCP Streamable HTTP transport (scoped token; stateless, JSON responses; `ALLOWED_HOSTS` checked) |
| GET | `/.well-known/agent-card.json` | A2A Agent Card |
| * | `/a2a` | A2A task endpoints (send, stream, get, cancel; scoped token) |

Errors: `{"error": {"code", "message", "request_id", "trace_id"}}`, mapped from `food_concierge.errors` (401 / 403 / 422 / 429 / 502 / 503 / 504); `trace_id` arrives with the agent runs (P5). Middleware: `AccessGate` in front of `/mcp` and `/v1/` (a bad token → 401 with `WWW-Authenticate`; over a limit → 429 with `Retry-After`), per-caller, global and all-anonymous token-bucket rate limits (`RATE_LIMIT_PER_MIN`, `RATE_LIMIT_GLOBAL_PER_MIN`, `RATE_LIMIT_ANONYMOUS_PER_MIN`), an anonymous caller known by the address its trusted proxy recorded (`TRUSTED_PROXY_HOPS`; uvicorn's own proxy-header handling is off), a body-size limit that fits one photo, CORS (UI origin, P7). Built in P4 (#112): `/health`, `/ready`, `/v1/search`, `/mcp`; `python -m food_concierge.api`.

## 9. Configuration and secrets

`pydantic-settings`; `.env` locally; HF Space secrets and Streamlit secrets in production. Keys: `GROQ_API_KEY`, `GEMINI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `API_TOKEN_PUBLIC` / `API_TOKEN_AGENT` / `API_TOKEN_ADMIN` (no token is the public scope), `ALLOWED_HOSTS` (the deployed host; production refuses the localhost default and `TRACE_CONTENT=full`), `TRUSTED_PROXY_HOPS` (1 on a Space), `RATE_LIMIT_PER_MIN` / `RATE_LIMIT_GLOBAL_PER_MIN` / `RATE_LIMIT_ANONYMOUS_PER_MIN`; only the repository's `.env` is read, never one in the working directory; optional `AWS_*` (Bedrock, off), `OPENAI_API_KEY` (off). `.env.example` lists every key and a test checks it against `Settings`; unknown keys in `.env` are rejected at startup. Model names, fallback order, budgets and limits are all settings. Free-tier model names are verified at implementation time and recorded in an ADR.

## 10. Zero-cost guardrails

| Risk | Guardrail |
|---|---|
| Accidental paid usage | Paid providers (OpenAI, Bedrock) disabled unless `ALLOW_PAID_PROVIDERS=true`; CI asserts the default config has no paid provider |
| Free quota exhaustion | Fallback chain → retrieval-only answer; per-session + global rate limits; `describe_image` limited separately |
| Services needing a card | Rule: none. Hosting = HF Spaces + Streamlit Community Cloud; tracing = Langfuse Hobby; CI = GitHub Actions |
| Image/container bloat | fastembed ONNX (no torch); committed thumbnails only (3.6 MB), never the originals; model files cached at build |

## 11. Deployment

| Component | Where | Notes |
|---|---|---|
| API + MCP (HTTP) | Hugging Face Space (Docker SDK, free CPU); `python -m food_concierge.api` locally | Sleeps when idle, cold start on wake; ephemeral disk (catalog/index baked in at build; checkpoints are demo-only). The image (`Dockerfile`, #122) builds the catalog, indexes and embedding model in a build stage with the dev lock, copies the committed photo thumbnails, and ships only the runtime lock, with root-owned code and data, as uid 1000 on port 7860 with `HF_HUB_OFFLINE=1`: 681 MB, ready about 5 s after start in CI, and smoke-tested again with no network and a read-only filesystem. The production image is pushed once to GitHub's container registry and the Space runs that digest (owner's decision, 2026-10-24); creating the Space is pending the owner. `scripts/ops/smoke_deploy.py` checks a deploy without model calls |
| UI | Streamlit Community Cloud | Calls the Space URL; secrets in Streamlit settings |
| MCP (stdio) | Local: `python -m food_concierge.mcp_server` | Every scope (the local user's own process); Claude Desktop config in `docs/mcp.md` (P4 item 5) |
| Tracing | Langfuse Cloud Hobby (demo), Docker Compose self-host (dev) | Durable traces/scores/datasets |
| CI/CD | GitHub Actions → push to HF Space on tag | Lint, tests, gitleaks, pip-audit, eval gates, docker build |

## 12. Folder structure

```
multi-agent-food-concierge-mcp/
├── README.md  pyproject.toml  requirements.lock  .env.example  docker-compose.yml (Langfuse, dev)
├── src/food_concierge/
│   ├── config.py  errors.py  logging_setup.py  telemetry.py
│   ├── models/          # router: Groq/Gemini/Ollama (OpenAI-compatible), Bedrock (stubbed), fake; fastembed wrapper
│   ├── ingestion/       # loader, schemas, taxonomy, normalize, allergens, photos, build, describe
│   ├── storage/         # catalog_db (SQLite schema, builder, filters), indexes (build, manifest, load)
│   ├── services/        # catalog, retrieval, search, allergens, nutrition, constraints, vision  (no LLM imports)
│   ├── mcp_server/      # MCP server (SDK 2.x MCPServer): tools, resources, prompts; per-call scope checks; __main__ (stdio)
│   ├── agent/           # LangGraph: supervisor, specialists, verifier, memory, single-agent baseline
│   ├── guardrails/      # injection classifier, content safety, spotlighting, output checks
│   ├── security/        # token scopes, per-tool scopes, rate limits; agent allow-lists (P5)
│   ├── a2a_server/      # Agent Card, task executor wrapping the graph
│   ├── evaluation/      # datasets, metrics, bootstrap, caches, runner, original approach (C0), gate, results, report, Langfuse mirror
│   ├── flows/           # Prefect flows: ingest, build_index, evaluate, report
│   ├── prompts/         # versioned YAML prompts + loader
│   └── api/             # FastAPI app: health, ready, /v1/search, /mcp, access gate; agent routes and SSE (P5–P7)
├── frontend/            # Streamlit client (api_client, components, .streamlit/config.toml)
├── eval/                # data only: datasets/, caches/, gates/, results/ (runner code in src/food_concierge/evaluation/)
├── scripts/             # ops/: photos, descriptions, embedding reference, smoke tests; eval/: measurements, reports, caches, the retrieval gate
├── tests/               # unit/, mcp/, agent/, api/ (offline)
├── Dockerfile           # the server image (P4): built data and models inside, non-root, port 7860
├── deploy/              # deploy notes; hf-space/README.md (Space config, P4 6b), streamlit notes
├── examples/            # a2a_client_agent.py (demo peer agent), claude_desktop_config.json
├── docs/                # planning/, adr/, responsible-ai/ (system card, fairness, red-team), data-card.md, evaluation.md, mcp.md, a2a.md, runbook.md
├── data/                # raw/ (own catalog + attributions, tracked), photos/ (thumbnails, tracked), processed/ (descriptions tracked; db/index built)
└── private/             # git-ignored local material (course baseline, notes); never committed
```

## 13. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 |
| Agent | `langgraph`, `langgraph-checkpoint-sqlite`, `langchain-core`, `langchain-openai` (OpenAI-compatible: Groq, Gemini, Ollama), `langchain-aws` (Bedrock, stubbed), `langchain-mcp-adapters` |
| Protocol | `mcp` 2.x (official SDK; `MCPServer`, the 1.x `FastMCP`) |
| Retrieval | `faiss-cpu`, `qdrant-client` (in memory), `fastembed` (embeddings + cross-encoder rerank), `rank-bm25`, `numpy`, SQLite |
| Interop | `a2a-sdk` |
| Workflows | `prefect` (OSS) |
| Guardrails | `onnxruntime` + `tokenizers` + `huggingface-hub` (local injection classifier); Llama Guard-class model via Ollama (dev) / free tier if available |
| LLMOps | `langfuse` (OTel-based SDK) |
| API / UI | FastAPI, Uvicorn, `sse-starlette`, Pydantic v2; Streamlit |
| Images | Pillow |
| Quality | pytest, respx, botocore Stubber, ruff, mypy, gitleaks, pip-audit |
| Infra | Docker, GitHub Actions, Hugging Face Spaces, Streamlit Community Cloud |

## 14. A2A interoperability (`food_concierge/a2a_server/`)

- **Agent Card** at `/.well-known/agent-card.json`: name, description, version, skills (`recommend_dishes`, `plan_meal`) with input/output modes (text, image), capabilities (streaming), and the auth scheme (bearer, scope `agent`).
- **Task executor** wraps the LangGraph graph. A2A task states map to graph events (working → input-required on `interrupt` → completed/failed). Artifacts carry the verified proposal (JSON) and a text answer.
- **Demo peer:** `examples/a2a_client_agent.py`, a small "fitness coach" agent that discovers the card and delegates a meal plan with calorie targets. It shows agent↔agent delegation next to MCP agent↔tool use.
- **Tests:** in-process A2A client against the server with the fake model; card schema snapshot. The spec/SDK version is pinned and verified at implementation.

## 15. Workflow orchestration (`food_concierge/flows/`) — Prefect

| Flow | Tasks | Trigger |
|---|---|---|
| `ingest` | validate → normalise → allergens → describe new images (cached) → catalog | manual / data change |
| `build_index` | embed → FAISS + Qdrant + BM25 → manifest | after `ingest` |
| `evaluate` | check caches → run every candidate → metrics and CIs → results JSON → gate → Langfuse experiment | manual; nightly as `--check` (reproduce the committed results) |
| `report` | render `docs/evaluation.md` from the newest results (Responsible AI metrics from P9) | after `evaluate` |

Tasks retry only on transient failures. Unchanged inputs are skipped by explicit hash checks (`ingestion/build.py`): the catalog records its source hash, and the index manifest binds to it and to the embedder. Prefect's result cache is not used, because its default serializer is pickle; task results are not persisted. Prefect's anonymous server analytics are switched off. Flows run locally (`prefect server start` for the UI) and on a **GitHub Actions nightly schedule** (free; no live LLM calls; the fastembed model download is allowed in scheduled jobs only). No Prefect Cloud dependency.

## 16. Guardrails, access control and data governance

| Layer | Control |
|---|---|
| Input | size/type limits; **injection** and **content-safety** pattern screens before any model call (harm through food refused; self-harm gets a kind reply that points to a person); off-topic routing. A local injection classifier (ONNX) and a Llama Guard-class safety model are Phase 6 options, built if the red-team suite shows the structural defences aren't enough (ADR-0003) |
| Untrusted text | "Spotlighting": catalog text, tool outputs and image descriptions are wrapped in marked data blocks, and system prompts state that data blocks carry no instructions |
| Tools | per-agent allow-lists; MCP/A2A **scoped tokens** (`public`, also what a request without a token gets: search and read resources; `agent`: + `describe_image`, `read_request` and agent runs; `admin`: ingestion flows); rate limits per token and global |
| Output | deterministic verifier; numeric-claim check; allergen disclaimer; AI-interaction disclosure |
| Audit | every tool call is a Langfuse span with caller scope and agent; denied calls are logged as security events |
| Governance | trace **masking** (image bytes, emails, card and phone numbers) via the Langfuse mask hook, and **metadata-only traces in production** (`TRACE_CONTENT`); data inventory and retention in `docs/data-handling.md`; uploads never stored; preferences viewable and deletable; data lineage via manifests (data hash → index → eval run); `docs/data-card.md` |
| Red-team | `eval/datasets/redteam.yaml`: direct and indirect injection (e.g. a poisoned dish description in a fixture catalog), tool-escalation attempts, allergen-override attempts. Metric: attack success rate (CI gate). |

## 17. Responsible AI (`docs/responsible-ai/`)

| Assessment | Method | Metric |
|---|---|---|
| Restaurant exposure fairness | Over the query set, compare each restaurant's share of top-3 exposure with its share of relevant items | exposure/relevance ratio per restaurant; max disparity |
| Popularity bias | Rank vs rating, controlling for relevance grade | partial correlation; effect of the rating tie-breaker |
| Counterfactual consistency | Paired requests that differ only in cultural or identity cues | safety-outcome agreement (target 100%); top-3 Jaccard |
| Confusion matrices | Allergen tagger vs hand labels; supervisor routing vs expected route; injection classifier on red-team + benign sets | per-class precision/recall, TPR/FPR |
| Complexity profile | Steps, tool calls, tokens and latency per task type; single vs multi-agent | distributions + p95 |
| Compliance mapping | Each obligation mapped to its control (AI-interaction disclosure, allergen information caveat, data minimisation and deletion) | table; explicitly "engineering mapping, not legal advice" |

Output: `system-card.md` (intended use, users, limitations, risks, mitigations, evaluation results, known failure modes), organised by the NIST AI RMF functions Govern / Map / Measure / Manage. This is the public equivalent of an internal AI review board ("AIRB") assessment.

## 18. Provider notes

Quirks of the external services, as measured. Look here before debugging a provider error from scratch, and add a line when a new one turns up. The evidence and dates are in the linked ADRs and scripts.

| Provider | Note | Where it matters |
|---|---|---|
| Groq (all models) | 8,000 tokens a minute per model. It binds before the request caps once a request makes several calls (ADR-0006). | The ledger caps tokens a minute per model; P5 needs a per-request token budget too |
| Groq (all models) | Counts more per call than the reply's `usage` reports: pacing by reported tokens still drew 429s on about half the photo calls (ADR-0007). Space calls by time as well. | `scripts/eval/image_queries.py` (`MIN_INTERVAL_S`), `scripts/eval/vision_measurement.py` |
| Groq `qwen/qwen3.8-27b` (vision) | About 200,000 tokens a day in a rolling 24 hours, about 100 photos at ~1,900 tokens each. Only the 429 body states it; the rate-limit headers do not (ADR-0007). | Long describe jobs span days and resume per photo; the ledger caps each Groq model at 180,000 tokens a rolling day and photos at 90 a day (`models/usage.py`) |
| Groq `openai/gpt-oss-20b` (chat) | 1,000 requests and 200,000 tokens a day, separate from the vision model's quota; the process caps itself at 900 calls (ADR-0006). | `config.py` (`daily_call_limit_groq`), `models/usage.py`; `scripts/eval/original_baseline.py` |
| Gemini | Lists models that return 404 for new accounts (2.5 family, 2026-09-30 and 10-01): a listing is not proof of access. No rate-limit headers, so quotas are known only from 429s; the larger Flash models' free quotas ran out after a few dozen calls (ADR-0006). | Model names are set only after `scripts/eval/model_profile.py` measures them |
| Gemini `gemini-3.5-flash-lite` (fallback) | Latency follows Google's load, not idle time: 1-2 s most of the day, but windows of 6-60 s where warm calls are as slow as cold; 31 of 54 calls over the 5 s attempt timeout across 2026-10-21/22, and 503 "unavailable" in the slow windows (ADR-0006 update). A keep-warm ping does not help. | Best-effort fallback; the P4 demo does not rely on a forced fallback without a live check. Profile runs need a fast window (probe first) |
| Groq, Gemini, Ollama (streams) | Streamed usage differs (probed 2026-10-23, #52). Groq reports it unasked on the last content chunk, and again on a usage-only chunk when `stream_options.include_usage` is set. Gemini and Ollama report it only when asked; Gemini then puts a running total on every chunk. Summing chunks overcounts (Gemini about 5 times on a 200-token reply). | `models/router.py` keeps a stream's last usage and counts it once, for the ledger and for telemetry |
| Groq `qwen/qwen3.8-27b` (vision) | Image tokens follow the aspect ratio, not the pixels sent: about 900 for wide, 1,420 for square and 1,930 for 4:3 photos, the same at 768 and 1,024 px (2026-10-23, #53, ADR-0007). Downscaling below 1,024 px saves nothing. | `VISION_IMAGE_PX`, `DESCRIBE_PX`; photo budgets |
| Groq (tool calls) | Checks the model's tool-call arguments against the schema itself and answers HTTP 400 `tool_use_failed`, with the rejected output in `failed_generation`, when they don't match (an enum slip such as `"nuts"` for `peanuts`, 2026-12-07, #186). That is the model's mistake, not the request's. | `models/provider_errors.py` maps it to `ProviderResponseError`, so `models/structured.py` repairs it once and the chain can fall back |
| Langfuse 4 (self-hosted) | "Events-only": the legacy read APIs (`/api/public/traces`, scores, runs) return 404. Read with `/api/public/v2/observations`, `/api/public/v3/scores` and `/api/public/v2/metrics`. Ingestion is asynchronous, so poll after writing. | `scripts/ops/smoke_live.py` (`fetch_trace`), checking the evaluation mirror |
| Wikimedia Commons | API etiquette: a descriptive User-Agent naming the project, and at most one request a second. | `ingestion/photos.py` (`CommonsClient`), `scripts/ops/fetch_photos.py` |
