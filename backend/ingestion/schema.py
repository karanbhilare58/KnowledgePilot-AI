from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class Document(BaseModel):
    document_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    filename: str

    file_type: str

    content: str

    page_number: int | None = None

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )
