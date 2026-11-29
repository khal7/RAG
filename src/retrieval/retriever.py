"""Search: score every chunk with BM25 and return the best locations."""
from src.chunking.model import Chunk
from src.chunking.model import MinimalSource
from src.retrieval.tokenizer import tokenize
from rank_bm25 import BM25Okapi


def search(query: str, bm25: BM25Okapi,
           chunks: list[Chunk],
           k: int) -> list[MinimalSource]:
    """Return the k best sources for a query, best first.

    The query is tokenized with the same tokenizer used for the chunks,
    BM25 scores every chunk, and the k highest scores are kept. Each
    result is converted to the grader's MinimalSource format.

    Args:
        query: The question to search for.
        bm25: A BM25 index built from the chunks, in the same order.
        chunks: The chunks the index was built from.
        k: Number of results to return. If k <= 0, nothing is returned.

    Returns:
        A list of at most k sources, ranked by decreasing score.
    """
    if k <= 0:
        return []
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    return [
        MinimalSource(
            file_path=chunks[i].file_path,
            first_character_index=chunks[i].char_start,
            last_character_index=chunks[i].char_end) for i in top]
