from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints
from typing import Annotated, Union

from src.constants.workflow import Decision

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Reel = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
SampleRef = Annotated[str, StringConstraints(min_length=1, max_length=120)]
ReadingText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Login(Request):
    email: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
    password: Annotated[str, StringConstraints(min_length=1, max_length=200)]


class Import(Request):
    name: Name
    csv: Annotated[str, StringConstraints(min_length=1, max_length=1_000_000)]


class RunRequest(Request):
    dataset_id: Annotated[str, StringConstraints(min_length=36, max_length=36)]
    label: Name
    parameter: FiniteFloat


class ReviewRequest(Request):
    decision: Decision
    samples: Annotated[list[Annotated[str, StringConstraints(min_length=1, max_length=120)]], Field(max_length=500)]
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)]


ReadingValue = Union[FiniteFloat, ReadingText, dict[str, FiniteFloat]]


class SegmentReading(Request):
    sample_id: SampleRef
    phase: ReadingValue | None = None
    treble_loss: ReadingValue | None = None


class SupplementRequest(Request):
    reel: Reel
    segments: Annotated[list[SegmentReading], Field(min_length=1, max_length=500)]
