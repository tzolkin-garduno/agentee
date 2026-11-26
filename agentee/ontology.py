"""Ontology (0.9.3 now): type signatures for the code checks, definitions for the agents' prompts.

The prompt text is built from the rdfs:comment of each class and relation, so the TTL file stays
the single source of the definitions. The output is deterministic, which keeps the prompt prefix
identical across calls (prompt caching).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import rdflib
from rdflib.namespace import OWL, RDFS

EE = rdflib.Namespace("https://w3id.org/economic-ecosystem/ontology#")

ORG_CLASSES = ("Individual", "Organization", "Firm", "Institution")
TECH_CLASSES = ("Task", "Asset", "Component", "Product")
CLASSES = ORG_CLASSES + TECH_CLASSES
PREDICATES = ("controls", "coordinatesWith", "hasComplementarityWith")

# predicate -> (subject layer, object layer); the ontology's type signatures
SIGNATURE = {
    "controls": ("org", "tech"),
    "coordinatesWith": ("org", "org"),
    "hasComplementarityWith": ("tech", "tech"),
}
SYMMETRIC = {"coordinatesWith", "hasComplementarityWith"}


def layer_of(cls: str) -> str:
    return "org" if cls in ORG_CLASSES else "tech"


def predicate_for(subj_layer: str, obj_layer: str) -> str | None:
    for p, sig in SIGNATURE.items():
        if sig == (subj_layer, obj_layer):
            return p
    return None


EXTRACTION_RULES = """\
Rules agreed for this project (they refine the definitions above):
- Control covers making, developing, designing, performing, operating, owning, using, buying, selling,
  reselling, distributing and deploying. The nuance stays in the quote.
- A firm controls its own offering, whatever its class.
- Brands and groups: a brand name is a Firm unless it clearly designates a product. A brand and its parent
  group are distinct Firms, linked only by coordinatesWith when the text states the link. The brand controls
  its offering; the group controls an item only when the text states the group's own relation to it.
- Joint development: when each actor's contribution is named, the contributions are complementary (and the
  actors coordinate). When only the joint product is named, both actors control it; no complementarity.
- Contract manufacturing: the manufacturer controls what it makes. A customer that only orders from a
  contract manufacturer does not control the item unless the text shows it took part in creating it.
- Technical primitives are technical or manufacturing terms, named (e.g. "Stellar microcontrollers") or
  generic (e.g. "logiciels", "puces", "véhicules électriques"). Record which.
- Non-technical terms are outside the ontology: goals, strategies, plans, financial figures and metrics,
  sales or commercial activities, organizational changes, slogans, bare verbs. They are not entities and
  take part in no relation.
- Organizational primitives must be identifiable actors (a named company, institution or person with a
  productive role). Generic groups such as "nos fournisseurs" or "les constructeurs" are not entities.
- Evidence is always required: extract only what the text states or describes. Collaborations induced by
  shared control or chains of complementarity are computed later, never extracted."""


@dataclass(frozen=True, eq=False)
class Terms:
    """What the code needs from an ontology file: classes per layer, predicates, signatures, symmetric predicates.
    Hashed by identity: terms() returns one cached object per file, which other caches key on."""
    org_classes: tuple[str, ...]
    tech_classes: tuple[str, ...]
    predicates: tuple[str, ...]
    signature: dict
    symmetric: frozenset

    @property
    def classes(self) -> tuple[str, ...]:
        return self.org_classes + self.tech_classes

    def layer_of(self, cls: str) -> str:
        return "org" if cls in self.org_classes else "tech"


@lru_cache(maxsize=4)
def terms(path: str) -> Terms:
    """Read the terms from the TTL (work plan A10): the subclasses (transitive) of OrganizationalPrimitive and
    TechnicalPrimitive, and the object properties whose domain and range are those two classes."""
    g = rdflib.Graph()
    g.parse(Path(path), format="turtle")
    layer = {EE.OrganizationalPrimitive: "org", EE.TechnicalPrimitive: "tech"}

    def subclasses(root) -> tuple[str, ...]:
        out = [c for c in g.transitive_subjects(RDFS.subClassOf, root) if c != root]
        order = {c: i for i, c in enumerate(g.subjects(RDFS.subClassOf, None))}
        return tuple(str(c).split("#")[-1] for c in sorted(out, key=lambda c: order.get(c, 1 << 30)))

    sig, sym = {}, set()
    for p in g.subjects(rdflib.RDF.type, OWL.ObjectProperty):
        d, r = g.value(p, RDFS.domain), g.value(p, RDFS.range)
        if d in layer and r in layer:
            name = str(p).split("#")[-1]
            sig[name] = (layer[d], layer[r])
            if (p, rdflib.RDF.type, OWL.SymmetricProperty) in g:
                sym.add(name)
    preds = tuple(p for p in PREDICATES if p in sig) + tuple(sorted(set(sig) - set(PREDICATES)))
    return Terms(subclasses(EE.OrganizationalPrimitive), subclasses(EE.TechnicalPrimitive), preds, sig,
                 frozenset(sym))


@lru_cache(maxsize=4)
def ontology_text(path: str) -> str:
    g = rdflib.Graph()
    g.parse(Path(path), format="turtle")
    version = g.value(rdflib.URIRef("https://w3id.org/economic-ecosystem/ontology"), OWL.versionInfo)
    parts = [f"ONTOLOGY (Economic Ecosystem, version {version})", "", "Classes:"]
    for name in ("OrganizationalPrimitive", *ORG_CLASSES, "TechnicalPrimitive", *TECH_CLASSES):
        parts.append(f"- {name}: {g.value(EE[name], RDFS.comment)}")
    parts += ["", "Relations:"]
    for name in PREDICATES:
        parts.append(f"- {name}: {g.value(EE[name], RDFS.comment)}")
    parts += ["", EXTRACTION_RULES]
    return "\n".join(parts)
