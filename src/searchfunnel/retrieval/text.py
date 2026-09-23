"""Text analysis shared by indexing and querying. Any change here needs a re-index.

Pipeline: strip HTML tags -> lowercase -> split on non-alphanumerics (Unicode-aware,
so "café" stays whole and "10-in-1" becomes 10, in, 1) -> drop English stopwords ->
Snowball (Porter2) stemming.
"""

import re

import Stemmer

TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[^\W_]+")

# Small list on purpose. "no", "not" and "without" are kept: they carry meaning in
# product queries ("gel polish kit without uv light").
# fmt: off
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with",
})
# fmt: on

_stemmer = Stemmer.Stemmer("english")


def tokenize(text: str | None) -> list[str]:
    if not isinstance(text, str):  # None, or NaN from pandas for a missing field
        return []
    tokens = TOKEN_RE.findall(TAG_RE.sub(" ", text).lower())
    return _stemmer.stemWords([t for t in tokens if t not in STOPWORDS])
