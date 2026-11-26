# qwen against opus_ref

## Accepted edges (matched on document, predicate and normalised endpoint names)

| Predicate | opus_ref | qwen | both | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| controls | 146 | 117 | 59 | 0.50 | 0.40 | 0.45 |
| coordinatesWith | 16 | 12 | 10 | 0.83 | 0.62 | 0.71 |
| hasComplementarityWith | 11 | 11 | 5 | 0.45 | 0.45 | 0.45 |
| **all** | 173 | 140 | 74 | 0.53 | 0.43 | 0.47 |

## Organizational layer

- Actors with an accepted edge: opus_ref 22, qwen 18, Jaccard 0.67
- Coordination pairs (all documents): Jaccard 0.56

## opus_ref

- Models: claude-opus-5-5 (155)
- Model calls: verifier 87 calls, 344 s, 125111 in / 23767 out, resolver 43 calls, 108 s, 27936 in / 6829 out, extractor 25 calls, 419 s, 28775 in / 51361 out
- Agent runs: verifier COMPLETED 85 (mean steps 1.0), extractor COMPLETED 25 (mean steps 1.0), resolver COMPLETED 22 (mean steps 2.0)
- Resolution: issuer_anchor/SAME 7, agent/DIFFERENT 7, agent/SAME 15, no_candidate/DIFFERENT 58, exact_alias/SAME 2, generic_new/DIFFERENT 123
- Relations: DUPLICATE 50, REJECTED 13, ACCEPTED 178
- Entities: tech/generic 123, org/named 36, tech/named 35

## qwen

- Models: mlx-community/Qwen3.5-35B-A3B-8bit@690e046ad0a7 (190)
- Model calls: resolver 29 calls, 57 s, 47269 in / 4361 out, verifier 121 calls, 342 s, 562929 in / 19002 out, extractor 40 calls, 636 s, 213250 in / 49576 out
- Agent runs: verifier COMPLETED 120 (mean steps 1.0), extractor COMPLETED 25 (mean steps 1.6), resolver COMPLETED 16 (mean steps 1.8)
- Resolution: issuer_anchor/SAME 8, agent/DIFFERENT 6, agent/SAME 10, no_candidate/DIFFERENT 74, exact_alias/SAME 2, generic_new/DIFFERENT 101
- Relations: DUPLICATE 46, REJECTED 33, ACCEPTED 141
- Entities: tech/generic 101, org/named 37, tech/named 49

## Coordination and complementarity edges only in opus_ref (sample)

- FCACT067975_20240201 hasComplementarityWith: tech:bess — tech:panneau anti explosion
- FCACT075091_20250701 coordinatesWith: iss:969500Y8FMHV2BHC0C87 — org:ekinops 360
- FCACT075091_20250701 coordinatesWith: iss:969500Y8FMHV2BHC0C87 — org:oneaccess
- FCECO080295_20251120 hasComplementarityWith: tech:application uta echarge — tech:tesla supercharger
- FCECO080295_20251120 hasComplementarityWith: tech:capacite de recharge publique et privee — tech:tesla supercharger
- FCECO080295_20251120 hasComplementarityWith: tech:tesla supercharger — tech:ticket fleet pro edenred
- FCMKW135521_20220720 coordinatesWith: iss:NL0000226223 — org:tsmc
- FCMKW135521_20220720 hasComplementarityWith: tech:famille de processeur au1 — tech:mise a jour ota
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel de base commun — tech:microcontroleur
- FCMKW136499_20250204 coordinatesWith: iss:96950065LBWY0APQIM86 — org:volkswagen
- FCMKW136499_20250204 coordinatesWith: org:audi — org:volkswagen
- FCMKW136499_20250204 coordinatesWith: org:porsche — org:volkswagen

## Coordination and complementarity edges only in qwen (sample)

- FCACT075091_20250701 coordinatesWith: org:ecotel — org:vgrd
- FCACT075091_20250701 hasComplementarityWith: tech:compose — tech:ekinop 360
- FCACT075091_20250701 hasComplementarityWith: tech:compose — tech:oneaccess
- FCACT075091_20250701 hasComplementarityWith: tech:ekinop 360 — tech:oneaccess
- FCMKW135521_20220720 coordinatesWith: org:cariad — org:st
- FCMKW135521_20220720 hasComplementarityWith: tech:architecture stellar — tech:ecu
- FCMKW135521_20220720 hasComplementarityWith: tech:architecture zonale — tech:systeme sur puce
- FCMKW135521_20220720 hasComplementarityWith: tech:composant de l ecu — tech:logiciel

## Reading (written by hand, 2026-11-12)

- **Speed (Qwen, local):** about 17.5 min of model time for 21 pages, so about 50 s per page, against
  2.8 min per page for the old backend (3.4× faster). At this rate a 40-hour run covers about 2,900 pages,
  just above the 45 s/page target. The verifier's input dominates (563k tokens): the local server
  recomputes the ~7k-token ontology prompt on every call, because it has no prompt-prefix cache yet.
- **Agreement with Opus:** F1 0.47 on all edges, 0.71 on `coordinatesWith`; 18 vs 22 actors (Jaccard 0.67).
  The ontology prompt and rules are identical; the differences come from the model.
- **Qwen-specific errors seen:** Ekinops' brands (`Ekinops 360`, `OneAccess`, `Compose`) typed as technical
  primitives, and "se compose" again read as a brand; `ST` not tied to the STMicroelectronics issuer;
  `VGRD` kept apart from `Volkswagen Group Retail Deutschland`. The extractor needed a second answer more
  often (mean 1.6 steps, 14 items dropped by the code checks); the verifier rejected 31 of 120.
- **Comparability:** this run used the plural/parenthesis normalisation for generic terms; the Opus run did not.
  The comparison applies the same normalisation to both, so the edge matching is like for like.
