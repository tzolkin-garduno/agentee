from agentee.text import norm_name, quote_in


def test_tech_plurals_and_parentheses():
    n = lambda x: norm_name(x, "tech")
    assert n("logiciel") == n("logiciels")
    assert n("système sur puce") == n("systèmes sur puces") == n("système sur puce (SoC)")
    assert n("sites de production") == n("sites de productions")
    assert n("Tesla Supercharger") == n("Tesla Superchargers")
    assert n("réseaux") == n("réseau")
    assert n("BESS") == "bess"            # -ss is not a plural
    assert n("(BESS)") == "bess"          # parentheses kept when they are the whole name
    assert n("bus") == "bus"              # short words untouched


def test_org_names():
    n = lambda x: norm_name(x, "org")
    assert n("Renault Group") == n("Groupe Renault") == n("Renault S.A.") == "renault"
    assert n("Volkswagen Group") == n("Volkswagen")
    assert n("STMicroelectronics N.V.") == "stmicroelectronics"


def test_quote_in():
    text = "Edenred s’associe à Tesla pour intégrer le réseau\nde stations Tesla Supercharger."
    assert quote_in("Edenred s'associe à Tesla pour intégrer le réseau de stations", text)
    assert quote_in("Edenred s'associe ... Tesla Supercharger", text)
    assert not quote_in("Edenred rachète Tesla", text)


# ---------------------------------------------------------------- numbered sentences (work plan C1)
from agentee.text import split_sentences  # noqa: E402


def sents(t):
    return [t[a:b] for a, b in split_sentences(t)]


def test_sentences_french_abbreviations_initials_decimals():
    t = "M. Dupont, directeur de la S.A. Renault, a signé. Le contrat porte sur 3.5 M€. En 2021, J. Martin a livré."
    assert sents(t) == ["M. Dupont, directeur de la S.A. Renault, a signé.", "Le contrat porte sur 3.5 M€.",
                        "En 2021, J. Martin a livré."]


def test_sentences_lines_headers_and_list_items():
    t = "## Partenariat\nLe Groupe a annoncé l'accord.\n- Batteries : 12 GWh.\n- Moteurs électriques"
    assert sents(t) == ["## Partenariat", "Le Groupe a annoncé l'accord.", "- Batteries : 12 GWh.", "- Moteurs électriques"]


def test_sentences_quotes_and_marks():
    assert sents("Il a dit « Nous livrerons. » Puis il est parti ! Est-ce vrai ? Oui… Peut-être.") == [
        "Il a dit « Nous livrerons. »", "Puis il est parti !", "Est-ce vrai ?", "Oui…", "Peut-être."]
    assert sents("Revenue rose 5% (vs. 2020). The Group, i.e. Renault, grew. See Fig. 3. Cf. note 12.") == [
        "Revenue rose 5% (vs. 2020).", "The Group, i.e. Renault, grew.", "See Fig. 3.", "Cf. note 12."]


def test_sentence_spans_are_exact_trimmed_and_cover_the_text():
    t = "  Premier point.  Second point !\n\n\n## Titre\n  - item un\nDernière phrase sans point"
    spans = split_sentences(t)
    assert all(t[a:b] == t[a:b].strip() and b > a for a, b in spans)
    assert all(b1 <= a2 for (_, b1), (a2, _) in zip(spans, spans[1:]))            # ordered, no overlap
    covered = "".join(t[a:b] for a, b in spans)
    assert "".join(t.split()) == "".join(covered.split())                          # nothing but whitespace lost
    assert split_sentences("") == [] and split_sentences("   \n ") == []
