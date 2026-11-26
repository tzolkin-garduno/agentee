# Pruning report, qwen_test

max_hops setting `half_diameter`: diameter 7 (largest connected piece, 99 primitives), hops used **4**.

| primitives | edges | anchors | kept | pruned | edges skipped |
|---|---|---|---|---|---|
| 272 | 278 | 239 | 248 | 24 | 23 |

Pruned by reason: {'no_anchor': 24}.
Kept by distance to the nearest anchor: {0: 239, 1: 2, 2: 7}.
Pruned as too far, by distance: none.

## Anchors

- ATOS ORIGIN (org)
- VALEO (org)
- ERAMET (org)
- ARKEMA (org)
- COMPAGNIE PLASTIC OMNIUM SE (org)
- MANITOU BF (org)
- SCHNEIDER ELECTRIC SE (org)
- FORVIA (org)
- RENAULT (org)
- BOLLORE (org)
- EIFFAGE (org)
- PEUGEOT S.A. (org)
- SAFT GROUPE S.A. (org)
- groupe indonésien Antam (org)
- Patrick BUFFET (org)

## Kept through hops (furthest first)

- produits GAUSSIN MTO (tech), 2 hops
- automoteur FULL ELEC de 25 tonnes (tech), 2 hops
- POWERPACK FULL ELEC (tech), 2 hops
- tests statiques et dynamiques (tech), 2 hops
- activité MTO (Make to order) (tech), 2 hops
- véhicules portuaires ATT (tech), 2 hops
- modules de la gamme ATT (tech), 2 hops
- GAUSSIN S.A. (org), 1 hops
- batteries TOYOTA (tech), 1 hops

## Pruned, no anchor in their piece

- DELTA PLUS GROUP (org)
- SAFTI GROUPE (org)
- SES (org)
- Softwire Digital Solutions (org)
- Universal Service Provision Fund (org)
- Elvex (org)
- Nigerian Government (org)
- satellite communications services (tech)
- Equipements de Protection Individuelle (EPI) (tech)
- solutions (tech)
- Information Technology and Capacity Building Services (tech)
- produits de protection de la tête (tech)
- framework (tech)
- Information framework (tech)
- skill transfer and capacity building programmes (tech)

## Pruned, too far

- none
