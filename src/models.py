"""Pydantic data models for the RAG pipeline."""

from typing import List
import uuid
from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Source file path and character range for a retrieved snippet."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Question entry without ground-truth answer or sources."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Question entry paired with ground-truth sources and answer."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Dataset of answered or unanswered RAG questions."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Retrieved sources for a single question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources and generated answer for a single question."""

    answer: str


class StudentSearchResults(BaseModel):
    """Batch search output across a dataset of questions."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Batch search and generated answer output across a dataset."""

    search_results: List[MinimalAnswer]
    k: int


class ChunkData(MinimalSource):
    """Indexed text chunk with its source span, content, and file hash."""

    content: str
    file_hash: str = ""
