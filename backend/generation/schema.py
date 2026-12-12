"""Provider-neutral contracts for grounded answer generation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvidencePassage(BaseModel):
    """An immutable source passage made available to an answer generator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(min_length=1)
    rank: int = Field(ge=1)
    filename: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    text: str = Field(min_length=1)


class EvidenceContext(BaseModel):
    """Bounded evidence supplied to one generation attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1, max_length=2_000)
    passages: list[EvidencePassage] = Field(default_factory=list)
    included_characters: int = Field(ge=0)
    excluded_passages: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_context(self) -> "EvidenceContext":
        evidence_ids = [passage.evidence_id for passage in self.passages]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Evidence IDs must be unique within a context")

        actual_characters = sum(len(passage.text) for passage in self.passages)
        if self.included_characters != actual_characters:
            raise ValueError(
                "included_characters must equal the combined passage text length"
            )
        return self


class AnswerClaim(BaseModel):
    """One factual statement and the retrieved passages cited for it."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4_000)
    evidence_ids: list[str] = Field(min_length=1, max_length=20)

    @field_validator("text")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Claim text cannot contain only whitespace")
        return value

    @field_validator("evidence_ids")
    @classmethod
    def normalize_evidence_ids(cls, values: list[str]) -> list[str]:
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("Evidence IDs cannot contain empty values")
        return list(dict.fromkeys(normalized))


class GeneratedAnswer(BaseModel):
    """Structured answer output; abstention is an explicit first-class state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["answered", "abstained"]
    claims: list[AnswerClaim] = Field(default_factory=list, max_length=50)
    abstention_reason: str | None = Field(default=None, max_length=1_000)

    @field_validator("abstention_reason")
    @classmethod
    def normalize_abstention_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("abstention_reason cannot contain only whitespace")
        return value

    @model_validator(mode="after")
    def validate_answer_state(self) -> "GeneratedAnswer":
        if self.status == "answered":
            if not self.claims:
                raise ValueError("An answered response must contain at least one claim")
            if self.abstention_reason is not None:
                raise ValueError("An answered response cannot include an abstention reason")
        else:
            if self.claims:
                raise ValueError("An abstained response cannot contain answer claims")
            if self.abstention_reason is None:
                raise ValueError("An abstained response requires an abstention reason")
        return self


class CitationValidationReport(BaseModel):
    """Structural citation-integrity result; it does not prove semantic support."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid: bool
    errors: list[str] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
