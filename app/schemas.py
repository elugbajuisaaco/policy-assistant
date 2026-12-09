"""Pydantic request and response models for the policy Q&A API."""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.answering import REFUSAL_ANSWER


class AskRequest(BaseModel):
    """Employee question submitted to the ask endpoint."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(strict=True, max_length=1000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must contain a non-whitespace character")
        return value


class CitationResponse(BaseModel):
    """Verified source citation returned by the answer service."""

    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    """Successful answer or policy refusal returned by the API."""

    question: str
    answered: bool
    answer: str
    citations: list[CitationResponse]

    @model_validator(mode="after")
    def validate_answer_citations(self) -> "AskResponse":
        if self.answered and not self.citations:
            raise ValueError("answered responses must include citations")
        if not self.answered and self.citations:
            raise ValueError("refused responses must not include citations")
        if not self.answered and self.answer != REFUSAL_ANSWER:
            raise ValueError("refused responses must use the standard refusal")
        return self


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
