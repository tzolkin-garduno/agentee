# qwen against opus_ref

## Accepted edges (matched on document, predicate and normalised endpoint names)

| Predicate | opus_ref | qwen | both | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| controls | 142 | 120 | 71 | 0.59 | 0.50 | 0.54 |
| coordinatesWith | 15 | 10 | 9 | 0.90 | 0.60 | 0.72 |
| hasComplementarityWith | 15 | 7 | 1 | 0.14 | 0.07 | 0.09 |
| **all** | 172 | 137 | 81 | 0.59 | 0.47 | 0.52 |

## Organizational layer

- Actors with an accepted edge: opus_ref 20, qwen 16, Jaccard 0.80
- Coordination pairs (all documents): Jaccard 0.56

## opus_ref

- Models: claude-opus-5-5 (156)
- Model calls: verifier 87 calls, 333 s, 122658 in / 24377 out, resolver 42 calls, 101 s, 28604 in / 6669 out, extractor 27 calls, 431 s, 33552 in / 53070 out
- Agent runs: verifier COMPLETED 86 (mean steps 1.0), extractor COMPLETED 25 (mean steps 1.1), resolver COMPLETED 21 (mean steps 2.0)
- Resolution: issuer_anchor/SAME 7, agent/DIFFERENT 6, agent/SAME 15, no_candidate/DIFFERENT 57, exact_alias/SAME 2, generic_new/DIFFERENT 121
- Relations: DUPLICATE 50, REJECTED 15, ACCEPTED 172
- Entities: tech/generic 121, org/named 31, tech/named 38

## qwen

- Models: mlx-community/Qwen3.5-35B-A3B-8bit@690e046ad0a7 (212)
- Model calls: verifier 134 calls, 249 s, 115608 in / 21302 out, resolver 33 calls, 53 s, 15530 in / 4770 out, extractor 45 calls, 575 s, 57683 in / 55867 out
- Agent runs: verifier COMPLETED 134 (mean steps 1.0), extractor COMPLETED 25 (mean steps 1.8), resolver COMPLETED 18 (mean steps 1.8)
- Resolution: agent/NOT_A_PRIMITIVE 1, issuer_anchor/SAME 9, agent/DIFFERENT 7, agent/SAME 10, no_candidate/DIFFERENT 73, exact_alias/SAME 2, generic_new/DIFFERENT 116
- Relations: DUPLICATE 58, REJECTED 58, ACCEPTED 137
- Entities: tech/generic 116, org/named 34, tech/named 52

## Coordination and complementarity edges only in opus_ref (sample)

- FCACT067975_20240201 hasComplementarityWith: tech:bess — tech:panneau anti explosion
- FCACT075091_20250701 coordinatesWith: iss:969500Y8FMHV2BHC0C87 — org:olfeo
- FCACT075091_20250701 coordinatesWith: org:ecotel — org:vgrd
- FCACT075091_20250701 hasComplementarityWith: tech:pare feu vnf — tech:ucpe
- FCECO080295_20251120 hasComplementarityWith: tech:application uta echarge — tech:tesla supercharger
- FCECO080295_20251120 hasComplementarityWith: tech:capacite de recharge publique et privee — tech:tesla supercharger
- FCMKW130472_20261029 coordinatesWith: iss:969500F7JLTX36OUI695 — org:alpine
- FCMKW135521_20220720 coordinatesWith: iss:NL0000226223 — org:tsmc
- FCMKW135521_20220720 hasComplementarityWith: tech:architecture stellar — tech:unite de controle electronique
- FCMKW135521_20220720 hasComplementarityWith: tech:chassis — tech:fonction logicielle
- FCMKW135521_20220720 hasComplementarityWith: tech:famille de processeur au1 — tech:mise a jour ota
- FCMKW135521_20220720 hasComplementarityWith: tech:fonction logicielle — tech:groupe transmission
- FCMKW135521_20220720 hasComplementarityWith: tech:fonction logicielle — tech:technologie de recharge
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel — tech:systeme sur puce
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel de base — tech:unite de controle electronique
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel de base commun — tech:microcontroleur
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel de base commun — tech:systeme sur puce
- FCMKW136499_20250204 coordinatesWith: org:audi — org:volkswagen
- FCMKW136499_20250204 coordinatesWith: org:porsche — org:volkswagen
- FCMKW136499_20250204 hasComplementarityWith: tech:developpement des vehicule — tech:jumeau virtuel

## Coordination and complementarity edges only in qwen (sample)

- FCACT075091_20250701 coordinatesWith: org:ecotel — org:volkswagen retail deutschland
- FCACT075091_20250701 hasComplementarityWith: tech:compose — tech:oneaccess
- FCACT075091_20250701 hasComplementarityWith: tech:oneaccess — tech:sd wan xpress
- FCMKW135521_20220720 hasComplementarityWith: tech:architecture stellar — tech:ecu
- FCMKW135521_20220720 hasComplementarityWith: tech:architecture zonale — tech:systeme sur puce
- FCMKW135521_20220720 hasComplementarityWith: tech:logiciel — tech:microcontroleur stellar
- FCMKW135521_20220720 hasComplementarityWith: tech:microcontroleur stellar — tech:systeme sur puce

## Reading (2026-11-13, both profiles re-run from a full wipe, same code, ontology 0.9.3)

- **Speed (Qwen):** 891 s clock time for 21 pages, **42 s per page** (target 45 s): extraction 576 s, resolution
  62 s, verification 252 s. Opus: 338 s (16 s per page, 6 parallel calls, about 3 USD).
- **Membership:** every committed primitive has one `MEMBERSHIP_DOMAIN` edge, in both profiles (Opus 148/148,
  Qwen 128/128).
- **Agreement:** F1 0.52 overall, `controls` 0.54, `coordinatesWith` 0.72; actors Jaccard 0.80.
- **Complementarity is the weak point (F1 0.09):**
  - Qwen's extractor misses most of them in the ST / Volkswagen document (Opus 12 accepted, Qwen 5) and in the
    Edenred / Tesla one (Opus 2, Qwen 0).
  - Qwen proposes complementarities between items merely listed together (`outil industriel` /
    `chaîne d'approvisionnement`, `véhicules 100 % électriques` / `véhicules hybrides`); the verifier rejects them.
  - Part of the gap is the matching, not the graph: `ECU` (Qwen) and `unités de contrôle électronique (ECU)` (Opus)
    are the same item but get different keys, so `architecture Stellar — ECU` counts as a miss.
- **Qwen-specific errors:** Ekinops' brands typed as products (as Opus did this time); `Compose` accepted as a
  product in two complementarities; `ST` kept apart from the STMicroelectronics issuer; `VGRD GmbH` apart from
  `Volkswagen Group Retail Deutschland`. The extractor needed a second answer more often (mean 1.8 steps vs 1.1);
  the verifier rejected 51 of 134 (Opus 12 of 86).
