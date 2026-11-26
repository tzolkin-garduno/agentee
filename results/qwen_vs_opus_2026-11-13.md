# qwen against opus_ref

## Accepted edges (matched on document, predicate and normalised endpoint names)

| Predicate | opus_ref | qwen | both | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| controls | 146 | 116 | 66 | 0.57 | 0.45 | 0.50 |
| coordinatesWith | 16 | 9 | 8 | 0.89 | 0.50 | 0.64 |
| hasComplementarityWith | 11 | 11 | 3 | 0.27 | 0.27 | 0.27 |
| **all** | 173 | 136 | 77 | 0.57 | 0.45 | 0.50 |

## Organizational layer

- Actors with an accepted edge: opus_ref 22, qwen 17, Jaccard 0.70
- Coordination pairs (all documents): Jaccard 0.47

## opus_ref

- Models: claude-opus-5-5 (155)
- Model calls: verifier 87 calls, 344 s, 125111 in / 23767 out, resolver 43 calls, 108 s, 27936 in / 6829 out, extractor 25 calls, 419 s, 28775 in / 51361 out
- Agent runs: verifier COMPLETED 85 (mean steps 1.0), extractor COMPLETED 25 (mean steps 1.0), resolver COMPLETED 22 (mean steps 2.0)
- Resolution: issuer_anchor/SAME 7, agent/DIFFERENT 7, agent/SAME 15, no_candidate/DIFFERENT 58, exact_alias/SAME 2, generic_new/DIFFERENT 123
- Relations: DUPLICATE 50, REJECTED 13, ACCEPTED 178
- Entities: tech/generic 123, org/named 36, tech/named 35

## qwen

- Models: mlx-community/Qwen3.5-35B-A3B-8bit@690e046ad0a7 (204)
- Model calls: resolver 31 calls, 49 s, 14440 in / 4431 out, verifier 133 calls, 245 s, 113798 in / 21026 out, extractor 40 calls, 615 s, 45505 in / 51194 out
- Agent runs: resolver RUNNING 1 (mean steps 0.0), verifier COMPLETED 132 (mean steps 1.0), extractor COMPLETED 25 (mean steps 1.6), resolver COMPLETED 16 (mean steps 1.9)
- Resolution: issuer_anchor/SAME 9, agent/DIFFERENT 6, agent/SAME 10, no_candidate/DIFFERENT 71, exact_alias/SAME 2, generic_new/DIFFERENT 115
- Relations: DUPLICATE 48, REJECTED 46, ACCEPTED 136
- Entities: tech/generic 115, org/named 36, tech/named 47

## Coordination and complementarity edges only in opus_ref (sample)

- FCACT067975_20240201 hasComplementarityWith: tech:bess — tech:panneau anti explosion
- FCACT075091_20250701 coordinatesWith: iss:969500Y8FMHV2BHC0C87 — org:ekinops 360
- FCACT075091_20250701 coordinatesWith: iss:969500Y8FMHV2BHC0C87 — org:oneaccess
- FCACT075091_20250701 hasComplementarityWith: tech:middleware de virtualisation ekinop oneos6 lim — tech:ucpe
- FCECO080295_20251120 hasComplementarityWith: tech:application uta echarge — tech:tesla supercharger
- FCECO080295_20251120 hasComplementarityWith: tech:capacite de recharge publique et privee — tech:tesla supercharger
- FCECO080295_20251120 hasComplementarityWith: tech:tesla supercharger — tech:ticket fleet pro edenred
- FCMKW130472_20261029 coordinatesWith: iss:969500F7JLTX36OUI695 — org:alpine
- FCMKW130472_20261029 coordinatesWith: iss:969500F7JLTX36OUI695 — org:dacia
- FCMKW135521_20220720 coordinatesWith: iss:NL0000226223 — org:tsmc
- FCMKW135521_20220720 hasComplementarityWith: tech:famille de processeur au1 — tech:mise a jour ota
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel — tech:systeme sur puce
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel de base commun — tech:microcontroleur
- FCMKW136499_20250204 coordinatesWith: iss:96950065LBWY0APQIM86 — org:volkswagen
- FCMKW136499_20250204 coordinatesWith: org:audi — org:volkswagen
- FCMKW136499_20250204 coordinatesWith: org:porsche — org:volkswagen

## Coordination and complementarity edges only in qwen (sample)

- FCACT075091_20250701 hasComplementarityWith: tech:compose — tech:ekinop 360
- FCACT075091_20250701 hasComplementarityWith: tech:compose — tech:oneaccess
- FCACT075091_20250701 hasComplementarityWith: tech:ekinop 360 — tech:oneaccess
- FCACT075091_20250701 hasComplementarityWith: tech:oneos6 lim — tech:ucpe
- FCMKW130472_20261029 coordinatesWith: iss:969500F7JLTX36OUI695 — org:rnaipl
- FCMKW135521_20220720 hasComplementarityWith: tech:architecture stellar — tech:ecu
- FCMKW135521_20220720 hasComplementarityWith: tech:architecture zonale — tech:systeme sur puce
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel — tech:microcontroleur stellar
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel de base — tech:microcontroleur stellar

## Reading (2026-11-13, second Qwen run, with the prompt-prefix cache)

Times come from the new `running_times` table (one row per document and stage); the 2026-11-12 run's times
come from `model_calls`.

| | 2026-11-12 (no cache) | 2026-11-13 (cache) |
|---|---:|---:|
| Model time, all agents | 1,035 s | 908 s |
| Extractor | 636 s, 40 calls | 615 s, 40 calls |
| Resolver | 57 s, 29 calls | 49 s, 31 calls |
| Verifier | 342 s, 121 calls (2.8 s/call) | 245 s, 133 calls (1.8 s/call) |
| Input tokens computed (cached) | 824k (0) | 174k (708k) |
| Seconds per page (model / clock) | 49 / — | 43 / 44 |
| F1, all edges | 0.47 | 0.50 |

- **Speed:** the cache cuts the verifier's time per call by about a third and brings the run under the 45 s/page
  target (44 s/page clock time; about 3,270 pages in 40 hours). The extractor is now two thirds of the time and
  is bound by writing its answer (51k output tokens), which the cache does not change.
- **Agreement:** F1 0.50 overall (0.47 before). Between the two runs, `coordinatesWith` went from 0.71 to 0.64
  and `hasComplementarityWith` from 0.45 to 0.27. Those predicates have only 16 and 11 reference edges, so a
  few edges move the score a lot; the cache changes rounding in the prompt processing, which is enough to change
  some greedy answers. Treat differences under about 0.1 on these small sets as run-to-run noise.
- **Incident:** Qwen once wrote a NUL character (`\u0000`) in an answer, which PostgreSQL refuses; the run stopped
  in the last document's resolution. NUL characters are now removed from local-model output, and the document
  resumed from its unresolved mentions. One resolver agent run of the failed attempt stays marked `RUNNING`.
