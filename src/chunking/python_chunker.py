
"""Python chunker: cut files at functions and classes, then by size."""
from pathlib import Path
import ast
from src.chunking.model import Chunk


def split_class_or_function(chunk: str, chunk_size: int) -> list[str]:
    """Split a text at line ends into pieces of at most chunk_size.

    Lines are added to a piece while it fits. A single line longer than
    chunk_size is cut by characters. No character is added or removed,
    so joining the pieces gives back the input.

    Args:
        chunk: The text to split.
        chunk_size: Maximum piece length in characters.

    Returns:
        The pieces, in order.
    """
    chunks: list[str] = []
    res = ""
    for line in chunk.splitlines(keepends=True):
        if len(line) > chunk_size:
            if res:
                chunks.append(res)
                res = ""
            i = 0
            while i < len(line):
                chunks.append(line[i:i + chunk_size])
                i += chunk_size
        elif len(res) + len(line) <= chunk_size:
            res += line
        else:
            chunks.append(res)
            res = line
    if res:
        chunks.append(res)
    return chunks


def split_statement_chunk(
        statement: list[str], chunk_size: int
) -> list[str]:
    """Join statement strings with newlines, then split them by size.

    Args:
        statement: Strings that make up the statement.
        chunk_size: Maximum piece length in characters.

    Returns:
        The pieces produced by split_class_or_function.
    """
    strings = "\n".join(statement)
    return (split_class_or_function(strings, chunk_size))


def between_nodes(start_line: int, end_line: int, lines: list[str]) -> str:
    """Return the text between the previous node and the current one.

    This keeps blank lines, comments and decorators in the chunk.

    Args:
        start_line: First line of the current node (counting from 1).
        end_line: Last line of the previous node.
        lines: All lines of the file, with their line endings.

    Returns:
        The gap text, possibly empty.
    """
    gap = lines[end_line: start_line - 1]
    return "".join(gap)


def get_statements(
    temp_chunk: str,
    accum_chunk: str,
    chunks: list[str],
    chunk_size: int
) -> str:
    """Merge a non-function statement into the chunk being built.

    Args:
        temp_chunk: Text of the new statement (with its leading gap).
        accum_chunk: Text of the chunk currently being built.
        chunks: List of finished chunks, updated in place.
        chunk_size: Maximum chunk length in characters.

    Returns:
        The text of the chunk that is still being built.
    """
    if len(temp_chunk) > chunk_size:
        if accum_chunk:
            chunks.append(accum_chunk)

        chunks.extend(split_statement_chunk([temp_chunk], chunk_size))
        return ""

    if len(accum_chunk) + len(temp_chunk) <= chunk_size:
        return accum_chunk + temp_chunk

    if accum_chunk:
        chunks.append(accum_chunk)

    return temp_chunk


def get_offset(lines: list[str]) -> list[int]:
    """Return the character position where each line starts.

    The list has one more item than ``lines``: the last number is the
    total length of the text. Lines must keep their line endings.

    Args:
        lines: Lines of a text, produced with keepends=True.

    Returns:
        The start offset of every line, plus the end of the text.
    """
    res: list[int] = []
    previous = 0
    for i in range(len(lines)):
        res.append(previous)
        previous += len(lines[i])
    res.append(previous)
    return res


def pieces_to_chunks(chunks: list[str], file_path: Path) -> list[Chunk]:
    """Turn consecutive text pieces into Chunk objects with positions.

    The pieces must follow each other in the file with nothing missing,
    so each one starts where the previous one ended.

    Args:
        chunks: Text pieces, in file order.
        file_path: Path of the file the pieces come from.

    Returns:
        One Chunk per piece, with char_start and char_end set.
    """
    result: list[Chunk] = []
    pos = 0
    for text in chunks:
        result.append(Chunk(file_path=str(file_path),
                            char_start=pos,
                            char_end=pos + len(text),
                            content=text))
        pos += len(text)
    return result


def chunk_python_file(file_path: Path, chunk_size: int = 2000) -> list[Chunk]:
    """Cut a Python file into chunks with exact positions.

    Top-level functions and classes are the natural cut points. Small
    pieces are merged while they fit, and big ones are split at line
    ends. If the file cannot be parsed, it is split by lines instead.

    Args:
        file_path: Path of the file to chunk.
        chunk_size: Maximum chunk length in characters.

    Returns:
        The chunks in file order, or an empty list for an empty file.
    """
    with open(file_path, encoding="utf-8", newline="") as f:
        code = f.read()
    if not code:
        return []
    try:
        node = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        pieces = split_class_or_function(code, chunk_size)
        return pieces_to_chunks(pieces, file_path)
    lines = code.splitlines(keepends=True)
    offsets = get_offset(lines)
    chunks: list[str] = []
    accum_chunk = ""
    if len(code) <= chunk_size:
        return [
            Chunk(
                content=code,
                char_start=0,
                char_end=len(code),
                file_path=str(file_path))]
    end = 0
    for n in node.body:
        start = n.lineno
        btw_node = between_nodes(start, end, lines)
        temp_chunk = ""
        if isinstance(n, ast.FunctionDef) or isinstance(n, ast.ClassDef):
            if n.end_lineno is None:
                continue
            end = n.end_lineno
            node_source = code[offsets[start - 1]:offsets[end]]
            temp_chunk = btw_node + node_source
            if len(temp_chunk) > chunk_size:
                if accum_chunk:
                    chunks.append(accum_chunk)
                chunks.extend(split_class_or_function(temp_chunk, chunk_size))
                accum_chunk = ""
            else:
                if len(accum_chunk) + len(temp_chunk) <= chunk_size:
                    accum_chunk += temp_chunk
                else:
                    if accum_chunk:
                        chunks.append(accum_chunk)
                    accum_chunk = temp_chunk
        else:
            if n.end_lineno is None:
                continue
            end = n.end_lineno
            node_source = code[offsets[start - 1]:offsets[end]]
            temp_chunk = btw_node + node_source
            accum_chunk = get_statements(
                temp_chunk, accum_chunk, chunks, chunk_size)

    if accum_chunk:
        chunks.append(accum_chunk)
    return pieces_to_chunks(chunks, file_path)
