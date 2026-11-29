"""Tokenizer shared by the index (chunks) and the search (queries)."""
import re


def tokenize(text: str) -> list[str]:
    """Split a text into lowercase words for BM25.

    Words are found with a regex that keeps dashes and apostrophes
    inside a word. Each word is kept whole, and words containing an
    underscore or a dash are also added as pieces, so that
    ``get_num_tokens`` matches ``get``, ``num`` and ``tokens``. The
    same function must be used for chunks and for queries.

    Args:
        text: The text to tokenize (chunk content, file path or query).

    Returns:
        The list of lowercase tokens, with duplicates kept.
    """
    words = re.findall(r"\b\w+(?:[-']\w+)*\b", text)

    result: list[str] = []
    for w in words:
        w = w.lower()
        result.append(w)
        if "_" in w:
            result.extend(p for p in w.split("_") if p)
        if "-" in w:
            result.extend(p for p in w.split("-") if p)
    return result
