# 0001. Retrieval stack: hybrid RRF with de-duplication, provisionally

- Status: accepted, provisional (2026-12-05). The owner's grades (#42) confirm or supersede it under the Phase 3 rules (#47)
- Date: 2026-12-05
- Requirements: PRD §6 (F2 dish search, F8 constraints enforced in tools), §7 (retrieval-only p95 ≤ 300 ms on the Space; zero cost)

## Context

Phase 3 set out to choose the production retrieval stack from graded dev-split evidence (`docs/planning/phases.md`, Phase 3), and said production defaults wouldn't change until this ADR was accepted. The grades (#42) have been pending since 2026-10-11. Meanwhile the MCP tools and `/v1/search` served the Phase 2 default: dense FAISS, no de-duplication, no rerank. The 2026-12-04 audit (H1) found that it's the weakest stack on the evidence that exists, and that Phase 5's agents will build on whichever stack serves. The owner chose to decide now, provisionally, and keep the graded decision for later.

**Evidence.**
- Target-dish metrics on the 21 known-item and described queries (`docs/evaluation.md`, 2026-11-05, #146), with paired bootstrap 95% intervals:

  | Stack | Hit@1 | MRR | MRR, described (9) |
  |---|---|---|---|
  | dense (production until now) | 0.905 [0.762, 1.000] | 0.944 [0.857, 1.000] | 0.870 [0.704, 1.000] |
  | hybrid RRF + de-duplication | 0.952 [0.857, 1.000] | 0.976 [0.929, 1.000] | 0.944 [0.833, 1.000] |
  | hybrid + rerank 10 + de-duplication | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

  Every stack has Hit@3 1.000 and Violation@3 0.000. The intervals overlap (n = 21), but every point estimate goes the same way.
- With the real models (owner's laptop, 2026-12-05), dense returns `Masala Chai, Dal Makhani, Dal Makhani` for "dal chawal", Margherita twice for "a pizza" and Masala Chai twice for "masala chai". Hybrid with de-duplication returns `Dal Makhani, Cholar Dal, Medu Vada`; `Pepperoni, Margherita, Paneer Tikka Pizza`; and `Masala Chai, Irani Chai, Masala Chaas`.
- Latency, same run, 100 searches through `SearchService` at k = 5: dense p50 4.8 ms, p95 6.3 ms; hybrid with de-duplication p50 5.0 ms, p95 5.8 ms. The rerank adds about 120 ms at the median at depth 10 (Phase 3 profile), not yet measured on the Space.
- Weak match reads the dense list's best cosine in every stack since #174, so it flags the same queries under hybrid as under dense ("asdfghjkl" and "what is the weather" weak; "rogan josh" and "ramen" not).

## Options

1. **Keep dense until the grades exist.** No deviation from the plan, but it keeps serving the duplicates and misses above while Phase 5 is built on it, for as long as the grading waits.
2. **Hybrid RRF + `dish_key` de-duplication.** Better or equal on every measured point estimate, fixes the duplicates, costs about 0.2 ms. BM25 helps exact dish names ("rogan josh"); the dense list covers descriptions.
3. **Hybrid + cross-encoder rerank at depth 10, + de-duplication.** Best point estimates, but about 120 ms more per search, unmeasured on the Space's CPU, and the reranker is a second model to load in the image.

## Decision

Option 2, as `PRODUCTION` in `services/retrieval.py`: `RetrievalConfig(mode="hybrid", dedupe=True)` on FAISS, RRF k = 60 and 20 results per list, as evaluated. The PR retrieval gate guards this stack (`eval/gates/retrieval_baseline.json`), and a test keeps the two equal.

It is provisional, a deviation from the Phase 3 plan that the owner accepted: the evidence is in-sample, ungraded and n = 21. The test split stays untouched until the graded decision.

## Consequences

- Search returns one item per dish, so Recall@10 on a target dish's items falls from 1.000 to 0.976: a dish served by several restaurants shows once. `find_similar` and `exclude_ids` paging work as before.
- Rankings that clients saw change for many queries. The tool schemas don't.
- **Revisit** when the grades (#42) arrive: run the dev split under the pre-registered rules (#47); this ADR is then confirmed or superseded by a new one, and the single test-split run follows. Also revisit the rerank when its latency on the Space is measured (#121), and if a weak-match recalibration (#143) depends on the stack.
