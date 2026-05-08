from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from hashlib import sha256
from typing import Any

from .models import DataSample, GeneratedResult, ProcessedSample, SampleStatus, TaskConfig


class OutputParser:
    def __init__(self, config: TaskConfig) -> None:
        self.config = config

    def parse(self, result: GeneratedResult) -> DataSample:
        payload = self._loads_json(result.raw_output)
        instruction = str(payload.get("instruction", "")).strip()
        sample_input = str(payload.get("input", "")).strip()
        output = str(payload.get("output", "")).strip()
        if not instruction or not output:
            raise ValueError("parsed sample requires non-empty instruction and output")

        metadata = {
            "task_id": result.task_id,
            "sample_id": result.sample_id,
            "seed_id": result.seed.id,
            "seed": result.seed.values,
            "model": self.config.model_name,
            "backend": self.config.backend,
            "task_type": self.config.task_type,
            "retry_count": result.retry_count,
            "status": SampleStatus.PARSED.value,
        }
        return DataSample(
            id=result.sample_id,
            instruction=instruction,
            input=sample_input,
            output=output,
            metadata=metadata,
        )

    @staticmethod
    def _loads_json(text: str) -> dict[str, Any]:
        stripped = text.strip()
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", stripped, flags=re.S)
            if not match:
                raise
            data = json.loads(match.group(0))

        if not isinstance(data, dict):
            raise ValueError("model output JSON must be an object")
        return data


class CleaningStrategy(ABC):
    @abstractmethod
    def clean(self, sample: DataSample) -> tuple[bool, str | None]:
        raise NotImplementedError


class BasicRuleCleaner(CleaningStrategy):
    def __init__(self, min_output_length: int) -> None:
        self.min_output_length = min_output_length

    def clean(self, sample: DataSample) -> tuple[bool, str | None]:
        if len(sample.output) < self.min_output_length:
            return False, "output_too_short"
        if sample.instruction == sample.output:
            return False, "instruction_equals_output"
        if any(marker in sample.output for marker in ["{topic}", "{text}", "TODO"]):
            return False, "template_marker_left"
        return True, None


class Deduplicator:
    def __init__(self) -> None:
        self.seen_hashes: set[str] = set()

    def is_duplicate(self, sample: DataSample) -> bool:
        normalized = self._normalize(sample.instruction + "\n" + sample.output)
        digest = sha256(normalized.encode("utf-8")).hexdigest()
        if digest in self.seen_hashes:
            return True
        self.seen_hashes.add(digest)
        return False

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", "", text).lower()


class EvaluationStrategy(ABC):
    @abstractmethod
    def score(self, sample: DataSample) -> float:
        raise NotImplementedError


class RuleBasedEvaluator(EvaluationStrategy):
    def score(self, sample: DataSample) -> float:
        score = 0.4
        if len(sample.instruction) >= 8:
            score += 0.15
        if len(sample.output) >= 60:
            score += 0.25
        if any(word in sample.output for word in ["定义", "作用", "场景", "实现", "机制"]):
            score += 0.1
        if sample.output.endswith(("。", ".", "！", "!")):
            score += 0.1
        return min(score, 1.0)


class QualityGate:
    def __init__(
        self,
        cleaner: CleaningStrategy,
        deduplicator: Deduplicator,
        evaluator: EvaluationStrategy,
        quality_threshold: float,
    ) -> None:
        self.cleaner = cleaner
        self.deduplicator = deduplicator
        self.evaluator = evaluator
        self.quality_threshold = quality_threshold

    def process(self, sample: DataSample) -> ProcessedSample:
        passed, reason = self.cleaner.clean(sample)
        if not passed:
            sample.metadata["status"] = SampleStatus.REJECTED.value
            sample.metadata["reject_reason"] = reason
            return ProcessedSample(sample, 0.0, SampleStatus.REJECTED, reason)

        if self.deduplicator.is_duplicate(sample):
            sample.metadata["status"] = SampleStatus.REJECTED.value
            sample.metadata["reject_reason"] = "duplicate"
            return ProcessedSample(sample, 0.0, SampleStatus.REJECTED, "duplicate")

        score = self.evaluator.score(sample)
        sample.metadata["quality_score"] = score
        if score < self.quality_threshold:
            sample.metadata["status"] = SampleStatus.REJECTED.value
            sample.metadata["reject_reason"] = "quality_below_threshold"
            return ProcessedSample(sample, score, SampleStatus.REJECTED, "quality_below_threshold")

        sample.metadata["status"] = SampleStatus.EVALUATED.value
        return ProcessedSample(sample, score, SampleStatus.EVALUATED)


def create_quality_gate(config: TaskConfig) -> QualityGate:
    return QualityGate(
        cleaner=BasicRuleCleaner(config.min_output_length),
        deduplicator=Deduplicator(),
        evaluator=RuleBasedEvaluator(),
        quality_threshold=config.quality_threshold,
    )
