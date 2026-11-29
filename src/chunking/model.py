"""Pydantic data models exchanged between the stages of the pipeline."""
from pydantic import BaseModel, Field
from typing import List
import uuid


class Chunk(BaseModel):
    """A piece of a source file, with its exact position in that file.

    Attributes:
        content: The text of the chunk (an exact copy of the file).
        file_path: Path of the file, as written in the corpus.
        char_start: Index of the first character in the file.
        char_end: Index just after the last character in the file.
    """

    content: str
    file_path: str
    char_start: int
    char_end: int


class MinimalSource(BaseModel):
    """A source location in the format expected by the grader."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without a known answer (what the search reads)."""

    question_id: str = Field(default_factory=lambda:
                             str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference sources and answer (ground truth)."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset file: a list of answered or unanswered questions."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources retrieved for one question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The retrieved sources of one question, plus a generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output file of search_dataset: all results and the value of k."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output file of answer_dataset: all answers and the value of k."""

    search_results: List[MinimalAnswer]
    k: int
