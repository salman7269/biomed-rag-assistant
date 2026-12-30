"""Shared text analysis. Both retrievers tokenise the same way, so a comparison between
them measures the ranking model and not an accident of preprocessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*")
STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those of in on at to for from with
    without by as is are was were be been being has have had do does did not no nor so
    such it its they them their there here we our you your he she his her who whom which
    what when where why how all any both each few more most other some only own same too
    very can will just should now into over under between during after before above below
    """.split()
)


def stem(word: str) -> str:
    """Reduce a word to a matching key, so singular and plural forms land together.

    Deliberately not a full stemmer. It normalises the endings that actually cost
    retrieval recall in this corpus (plaque/plaques, score/scores, reduce/reduced/reducing)
    and leaves everything else alone. Words of different parts of speech are not forced
    together: "resistance" and "resistant" keep separate keys, which is the conservative
    choice when the alternative is collapsing terms that mean different things.
    """
    if len(word) <= 3:
        return word

    # Plural nouns and third-person verbs. Order matters: the broad trailing-s rule must
    # run last, and must not fire on words that simply end in ss, us or is.
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ses") and len(word) > 4:
        word = word[:-1]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is", "as")):
        # The guarded endings are singulars and acronyms (bias, virus, analysis, GWAS).
        # Stripping their s would make them unmatchable against their own plural.
        word = word[:-1]

    for suffix in ("ingly", "edly", "ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break

    # Dropping a trailing e last is what makes reduce / reduced / reducing agree: the
    # inflected forms lose it anyway, so the base has to lose it too.
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def tokenise(text: str, *, drop_stopwords: bool = True, apply_stem: bool = True) -> list[str]:
    """Lowercase word tokens, optionally without stopwords and lightly stemmed."""
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    if apply_stem:
        tokens = [stem(t) for t in tokens]
    return tokens


@dataclass(frozen=True)
class Analyzer:
    """A named tokenisation policy, so an ablation can vary it and measure the difference."""

    drop_stopwords: bool = True
    apply_stem: bool = True

    @property
    def name(self) -> str:
        parts = []
        if not self.drop_stopwords:
            parts.append("keep-stopwords")
        if not self.apply_stem:
            parts.append("no-stemming")
        return "+".join(parts) or "default"

    def __call__(self, text: str) -> list[str]:
        return tokenise(text, drop_stopwords=self.drop_stopwords, apply_stem=self.apply_stem)


DEFAULT_ANALYZER = Analyzer()
