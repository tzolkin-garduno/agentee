# Build step 8: batched decoding on the whole of qwen_test (50 chunks) vs sequential

| Measure | Sequential (steps 4–7) | Batched (batch 4, 4 in flight) |
|---|---:|---:|
| Extraction wall time | 569 s (11.4 s/chunk) | 255 s (5.1 s/chunk) |
| Wall time, all stages | ≈ 791 s (15.8 s/chunk) | ≈ 407 s (8.1 s/chunk) |
| Extractor calls / output tokens | 54 / 54993 | 55 / 49462 |
| Mentions | 502 | 437 (-13%) |
| Relations (drafts) | 400 | 320 (-20%) |
| Chunks with at least one relation | 31 | 31 |
| Accepted lead relations | 215 | 179 (-17%) |
| Verifier rejection rate | 66% | 62% |

Accepted per predicate: sequential {'controls': 180, 'coordinatesWith': 33, 'hasComplementarityWith': 2}; batched {'coordinatesWith': 38, 'controls': 137, 'hasComplementarityWith': 4}.
Accepted edges (chunk, predicate, normalised names): 126 in both, 89 only sequential, 53 only batched (Jaccard 0.47).
Sequences decoding together when an extractor call was admitted: 1: 1, 2: 1, 3: 3, 4: 50.
Stage wall times this run (s): EXTRACTED pass 255, RESOLVED 41, VERIFIED 111, COMMITTED 0, COMMITTED_PG 0.
Repairs: dropped 36, sent_to_patch 20, sid_fixed 19, snap_mention 15, dropped_non_technical 9, dropped_self 4, dropped_duplicate 2.
