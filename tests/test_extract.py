"""Extractor v0.2 code paths (work plan §4.5): locating mentions, repairs, patch decision, quotes from sentence ids.
No database and no model."""
from __future__ import annotations

from agentee.config import load_settings
from agentee.extract import build_quote, locate, merge, needs_patch, repair, schemas
from agentee.ontology import terms
from agentee.text import quote_in, split_sentences

TEXT = ("## Partenariat\n"
        "Renault et STMicroelectronics développent des puces pour véhicules électriques. "
        "Le Groupe produit des batteries à Douai.\n"
        "Le chiffre d'affaires progresse de 3.5 %.")
T = terms(str(load_settings("qwen_test").ontology_path))
SC = schemas(T)
SENT = {k: {"sid": k, "char_start": a, "char_end": b, "text": TEXT[a:b]}
        for k, (a, b) in enumerate(split_sentences(TEXT), 1)}


def M(id, text, sid, cls="Firm", naming="named", issuer_ref=False):
    return SC.Mention(id=id, text=text, sid=sid, cls=cls, naming=naming, issuer_ref=issuer_ref)


def R(pred, s, o, sids):
    return SC.Relation(predicate=pred, subject=s, object=o, sids=sids)


def test_sentences_of_the_fixture():
    assert [x["text"] for x in SENT.values()] == [
        "## Partenariat", "Renault et STMicroelectronics développent des puces pour véhicules électriques.",
        "Le Groupe produit des batteries à Douai.", "Le chiffre d'affaires progresse de 3.5 %."]


def test_locate_exact_wrong_sid_case_and_fuzzy():
    sid, a, b, src = locate("STMicroelectronics", 2, SENT)
    assert (sid, TEXT[a:b], src) == (2, "STMicroelectronics", "STMicroelectronics")
    assert locate("batteries", 2, SENT)[0] == 3                                 # wrong sid: found in s3
    sid, a, b, src = locate("VEHICULES ELECTRIQUES", 2, SENT)                   # case and accents
    assert src == "véhicules électriques" and TEXT[a:b] == src
    sid, a, b, src = locate("STMicroelectronic", 2, SENT)                       # fuzzy, snapped to the source
    assert src.startswith("STMicroelectronic") and TEXT[a:b] == src
    assert locate("Volkswagen", 2, SENT) is None


def test_repairs_and_problems():
    ans = SC.Extraction(
        mentions=[M("m1", "Renault", 2), M("m2", "STMicroelectronics", 2), M("m3", "puces", 2, "Component", "generic"),
                  M("m4", "le Groupe", 3, issuer_ref=True), M("m5", "batteries", 2, "Product", "generic"),
                  M("m6", "chiffre d'affaires", 4, "Product", "generic"), M("m7", "Douai", 3, "Organization", "generic"),
                  M("m8", "Tesla", 2)],
        relations=[R("controls", "m1", "m3", [2]), R("controls", "m3", "m2", [2]),          # swapped
                   R("coordinatesWith", "Renault", "m2", [2]),                               # endpoint by surface
                   R("controls", "m4", "m4", [3]), R("controls", "m1", "m3", [2]),           # self, duplicate
                   R("controls", "m1", "m2", [2]),                                           # org -> org: problem
                   R("controls", "m4", "m5", [3, 9]),                                        # sid 9 dropped
                   R("controls", "m4", "m8", [3])])                                          # m8 invalid
    r = repair(ans, SENT, T)
    kinds = {(i, k) for i, k, _ in r.repairs}
    assert ("m5", "sid_fixed") in kinds and ("m6", "dropped_non_technical") in kinds
    assert {("r2", "swapped_endpoints"), ("r3", "endpoint_by_surface"), ("r4", "dropped_self"),
            ("r5", "dropped_duplicate"), ("r7", "dropped_sids")} <= kinds
    assert set(r.mentions) == {"m1", "m2", "m3", "m4", "m5"}
    probs = dict(r.problems)
    assert "named actor" in probs["m7"] and "not in the passage" in probs["m8"]
    assert "needs org -> tech" in probs["r6"] and "m8 is invalid" in probs["r8"]
    rels = [(x["predicate"], x["subject"], x["object"], x["sids"]) for x in r.relations]
    assert rels == [("controls", "m1", "m3", [2]), ("controls", "m2", "m3", [2]),
                    ("coordinatesWith", "m1", "m2", [2]), ("controls", "m4", "m5", [3])]
    assert r.n_items == 16 and len(r.problems) == 4 and not needs_patch(r, 0.3)   # 4/16 = 0.25
    assert needs_patch(r, 0.2)


def test_patch_merge_replaces_and_adds():
    ans = SC.Extraction(mentions=[M("m1", "Renault", 2), M("m2", "Nissan", 2), M("m3", "Toyota", 2),
                                  M("m4", "Ford", 2)],
                        relations=[R("coordinatesWith", "m1", "m2", [2])])
    r = repair(ans, SENT, T)
    assert len(r.problems) == 4 and needs_patch(r, 0.3)                          # 4 of 5 items invalid
    patch = SC.Patch(mentions=[M("m2", "STMicroelectronics", 2)], relations=[R("coordinatesWith", "m1", "m2", [2])])
    r2 = repair(merge(ans, patch, r, SC), SENT, T)
    assert not r2.problems and set(r2.mentions) == {"m1", "m2"} and len(r2.relations) == 1


def test_quotes_are_rebuilt_from_sentences_and_pass_the_quote_check():
    q1 = build_quote(TEXT, [2, 3], SENT)
    assert q1 == TEXT[SENT[2]["char_start"]:SENT[3]["char_end"]] and quote_in(q1, TEXT)
    q2 = build_quote(TEXT, [2, 4], SENT)
    assert " ... " in q2 and quote_in(q2, TEXT)
