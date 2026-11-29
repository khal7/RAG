
"""Pick the right chunker for each file of the corpus."""
from pathlib import Path
from .markdown_chunker import chunk_markdown_file
from .python_chunker import chunk_python_file
from .model import Chunk
from tqdm import tqdm


def call_right_chunker(root: Path, chunk_size: int) -> list[Chunk]:
    """Chunk every .py, .md and .txt file found under a folder.

    Python files go to the Python chunker, the others to the Markdown
    chunker. A file that fails is reported and skipped, so one bad file
    never stops the indexing.

    Args:
        root: Folder to scan recursively.
        chunk_size: Maximum chunk length in characters.

    Returns:
        The chunks of all files, in the order the files were read.
    """
    sfx = [".py", ".md", ".txt"]
    path_files = [path for path in root.rglob(
        "*") if path.suffix.lower() in sfx]
    chunks: list[Chunk] = []
    for p in tqdm(path_files):
        try:
            if p.suffix.lower() == ".py":
                chunks.extend(chunk_python_file(p, chunk_size))
            else:
                chunks.extend(chunk_markdown_file(p, chunk_size))
        except Exception as e:
            print("failed:", p, repr(e))
    return chunks


if __name__ == "__main__":
    chunk_size = 50
    root = Path("data/raw/vllm-0.10.1")
    chunks = call_right_chunker(root, chunk_size)
    print(chunks[0].file_path)
    print(len(chunks))
