"""Read a questions file (answered or unanswered) into question objects."""
from src.chunking.model import (
    RagDataset, AnsweredQuestion, UnansweredQuestion)
from pathlib import Path
import json


def load_dataset(
    path: Path
) -> list[AnsweredQuestion | UnansweredQuestion]:
    """Load the questions of a dataset JSON file.

    The same function reads both kinds of file: pydantic builds an
    AnsweredQuestion when an item has sources and an answer, and an
    UnansweredQuestion otherwise.

    Args:
        path: Path of the dataset JSON file.

    Returns:
        The list of questions, in file order.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
        pydantic.ValidationError: If the content has the wrong fields.
    """
    with open(path, 'r', encoding="utf-8") as file:
        data = json.load(file)

    return RagDataset(**data).rag_questions
