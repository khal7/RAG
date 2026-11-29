"""Save and load the chunks index (data/processed/chunks.json)."""
import json
from src.chunking.model import Chunk
from pathlib import Path
from src.retrieval.tokenizer import tokenize
from rank_bm25 import BM25Okapi


def load_chunks(path: Path) -> list[Chunk]:
    """Load the saved chunks from a JSON file.

    Args:
        path: Path of the chunks JSON file.

    Returns:
        The chunks, rebuilt as Chunk objects in the saved order.
    """
    with open(path, 'r', encoding="utf-8") as file:
        data = json.load(file)
    return [Chunk(**d) for d in data]


def dump_chunks(chunks: list[Chunk], path: Path) -> None:
    """Save chunks to a JSON file.

    Args:
        chunks: The chunks to save.
        path: Path of the JSON file to write. Its folder must exist.
    """
    with open(path, 'w', encoding='utf-8') as file:
        json.dump([c.model_dump() for c in chunks], file)


def build_bm25(chunks: list[Chunk]) -> BM25Okapi:
    """Build the BM25 index used by every search command.

    Each chunk is represented by the words of its text plus the words
    of its file path, so file names can match query words.

    Args:
        chunks: The chunks to index.

    Returns:
        A BM25Okapi index whose scores follow the order of chunks.
    """
    return BM25Okapi([tokenize(c.content) + tokenize(c.file_path)
                      for c in chunks])
