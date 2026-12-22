from typing import Literal

from pydantic import BaseModel, Field

Tone = Literal["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["a hopeful sci-fi story about survival"])
    category: str = "All"
    tone: Tone = "All"
    k: int = Field(10, ge=1, le=50)
    explain: bool = False 


class Book(BaseModel):
    book_id: str
    title: str
    authors: str
    category: str
    genres: str = ""
    thumbnail: str
    score: float | None = None   # Stage 2 final score


class SearchResponse(BaseModel):
    query: str
    results: list[Book]
    explanation: str | None = None


class Options(BaseModel):
    categories: list[str]
    tones: list[str]
