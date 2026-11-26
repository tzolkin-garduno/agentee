"""Text normalisation shared by the code checks: names (alias matching) and quotes (evidence checks)."""
from __future__ import annotations

import hashlib
import re
import unicodedata

# Legal forms and group words dropped from organisation names, so that "Renault Group", "Groupe Renault"
# and "Renault S.A." share the key "renault".
ORG_STOP = {"sa", "s a", "sas", "sasu", "se", "sca", "ag", "gmbh", "inc", "ltd", "plc", "nv", "bv", "spa", "llc",
            "corp", "corporation", "co", "company", "group", "groupe", "holding", "the", "le", "la", "les"}
QUOTE_MAP = str.maketrans({"’": "'", "‘": "'", "´": "'", "`": "'", "“": '"', "”": '"', "«": '"', "»": '"',
                           "–": "-", "—": "-", "‑": "-", " ": " ", " ": " "})


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def singular(tok: str) -> str:
    """Crude French/English singular: 'puces' -> 'puce', 'systemes' -> 'systeme', 'reseaux' -> 'reseau'."""
    if len(tok) > 3 and tok[-1] in "sx" and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def norm_name(name: str, layer: str) -> str:
    s = strip_accents(name.translate(QUOTE_MAP)).casefold()
    if layer == "tech":
        s = re.sub(r"\([^)]*\)", " ", s) if re.sub(r"\([^)]*\)", "", s).strip() else s  # drop "(SoC)", "(BESS)"
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(\w)\s+(?=\w\b)", r"\1", s)  # "s a" -> "sa", "n v" -> "nv"
    toks = s.split()
    if layer == "org":
        kept = [t for t in toks if t not in ORG_STOP]
        toks = kept or toks
    else:
        toks = [singular(t) for t in toks]
    return " ".join(toks)


def norm_text(s: str) -> str:
    """For quote matching: unify quotes/dashes/spaces, drop markdown header marks, collapse whitespace, casefold."""
    s = s.translate(QUOTE_MAP).replace("## ", " ")
    s = re.sub(r"-\s*\n\s*", "", s)          # hyphenation at line ends
    return re.sub(r"\s+", " ", s).strip().casefold()


def quote_in(quote: str, text: str) -> bool:
    """True if the quote appears verbatim (after normalisation) in text. Ellipses split the quote into
    segments that must appear in order."""
    t = norm_text(text)
    segs = [norm_text(x) for x in re.split(r"\.\.\.|…|\[\.\.\.\]|\[…\]", quote)]
    segs = [x.strip(" .,;:") for x in segs if len(x.strip(" .,;:")) >= 3]
    if not segs:
        return False
    pos = 0
    for seg in segs:
        i = t.find(seg, pos)
        if i < 0:
            return False
        pos = i + len(seg)
    return True


def mention_in(surface: str, text: str) -> bool:
    return norm_text(surface) in norm_text(text) or strip_accents(norm_text(surface)) in strip_accents(norm_text(text))


def quote_hash(quote: str) -> str:
    return hashlib.sha256(norm_text(quote).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ sentences (work plan C1)
# Words that end with a period without ending a sentence (French and English), compared casefolded, accents kept.
ABBREVIATIONS = {
    "m", "mm", "mme", "mmes", "mlle", "mlles", "me", "dr", "pr", "st", "ste", "cf", "etc", "env", "n°", "no", "nos",
    "art", "al", "p", "pp", "vol", "fig", "ex", "av", "bd", "approx", "vs", "mr", "mrs", "ms", "jr", "sr", "inc",
    "ltd", "co", "corp", "s.a", "s.a.s", "e.g", "i.e", "c.-à-d", "resp", "ref", "réf", "tél", "tel", "chap", "éd",
    "ed", "eds", "mio", "mrd", "md", "mds", "env", "hab", "min", "max", "sept", "oct", "nov", "déc", "janv", "févr",
    "avr", "juil", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "dec"}
_BOUNDARY = re.compile(r"[.!?…]+(?:\s?[\"'»”’)\]])*(?=\s+[\"'«“(\[]?[A-ZÀ-ÖØ-Þ0-9•\-–])")
_LAST_WORD = re.compile(r"(\S+)$")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Numbered-sentence spans of a chunk: [(char_start, char_end)], text[start:end] being one sentence without the
    surrounding whitespace. Every line (paragraph, list item, table row, "## header") is at least one sentence; a line
    is cut after . ! ? … followed by a space and a capital, a digit, a bullet or an opening quote, unless the period
    ends an abbreviation (M., Mme, n°, S.A., etc.) or an initial (J. Dupont). Decimals (3.5) are never cut."""
    spans: list[tuple[int, int]] = []

    def push(a: int, b: int) -> None:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            spans.append((a, b))

    pos = 0
    for line in text.splitlines(keepends=True):
        start, end = pos, pos + len(line)
        pos = end
        cut = start
        for m in _BOUNDARY.finditer(text, start, end):
            word = _LAST_WORD.search(text, cut, m.start())
            w = (word.group(1) if word else "").casefold().rstrip(".").lstrip("([\"'«“")
            if m.group(0).startswith(".") and (w in ABBREVIATIONS or (len(w) == 1 and w.isalpha())):
                continue                                   # abbreviation or initial: not a sentence end
            push(cut, m.end())
            cut = m.end()
        push(cut, end)
    return spans
