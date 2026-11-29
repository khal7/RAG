"""Read the text of a source location from the raw corpus files."""
from pathlib import Path
from src.chunking.model import MinimalSource


def get_source_text(source: MinimalSource) -> str:
    """Return the text covered by a source in its file.

    The file is read untouched (newline="") so the character positions
    match the ones used by the chunkers. If the file is missing or
    cannot be decoded, an empty string is returned instead of raising.

    Args:
        source: The source location (path and character range).

    Returns:
        The text between first_character_index and last_character_index,
        or an empty string if the file cannot be read.
    """
    try:
        with open(Path(source.file_path), encoding="utf-8",
                  newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return ""
    return text[source.first_character_index:
                source.last_character_index]
