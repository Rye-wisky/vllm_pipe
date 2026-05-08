from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SampleStatus(str, Enum):
    PENDING = "PENDING"
    PROMPT_READY = "PROMPT_READY"
    GENERATING = "GENERATING"
    GENERATED = "GENERATED"
    PARSED = "PARSED"
    CLEANED = "CLEANED"
    EVALUATED = "EVALUATED"
    STORED = "STORED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"


@dataclass(slots=True)
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512


@dataclass(slots=True)
class TaskConfig:
    task_id: str
    task_type: str
    model_name: str
    backend: str
    prompt_template: str
    input_path: str
    output_path: str
    metadata_path: str
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    min_output_length: int = 20
    quality_threshold: float = 0.55
    max_retries: int = 1
    concurrency: int = 8
    api_base: str = "http://localhost:8000/v1"


@dataclass(slots=True)
class SeedRecord:
    id: str
    values: dict[str, Any]


@dataclass(slots=True)
class PromptJob:
    task_id: str
    sample_id: str
    seed: SeedRecord
    prompt: str
    status: SampleStatus = SampleStatus.PROMPT_READY
    retry_count: int = 0
    error: str | None = None


@dataclass(slots=True)
class GeneratedResult:
    task_id: str
    sample_id: str
    seed: SeedRecord
    prompt: str
    raw_output: str
    retry_count: int = 0


@dataclass(slots=True)
class DataSample:
    id: str
    instruction: str
    input: str
    output: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProcessedSample:
    sample: DataSample
    quality_score: float
    status: SampleStatus
    reject_reason: str | None = None
