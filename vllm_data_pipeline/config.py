from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import SamplingConfig, TaskConfig


def load_task_config(path: str | Path) -> TaskConfig:
    config_path = Path(path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    base_dir = config_path.parent

    sampling_raw: dict[str, Any] = raw.get("sampling", {})
    sampling = SamplingConfig(
        temperature=float(sampling_raw.get("temperature", 0.7)),
        top_p=float(sampling_raw.get("top_p", 0.9)),
        max_tokens=int(sampling_raw.get("max_tokens", 512)),
    )

    def resolve(value: str) -> str:
        candidate = Path(value)
        if candidate.is_absolute():
            return str(candidate)
        return str((base_dir / candidate).resolve())

    return TaskConfig(
        task_id=raw["task_id"],
        task_type=raw.get("task_type", "sft_qa"),
        model_name=raw.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct"),
        backend=raw.get("backend", "vllm"),
        prompt_template=raw["prompt_template"],
        input_path=resolve(raw["input_path"]),
        output_path=resolve(raw["output_path"]),
        metadata_path=resolve(raw.get("metadata_path", "metadata.jsonl")),
        sampling=sampling,
        min_output_length=int(raw.get("min_output_length", 20)),
        quality_threshold=float(raw.get("quality_threshold", 0.55)),
        max_retries=int(raw.get("max_retries", 1)),
        concurrency=int(raw.get("concurrency", 8)),
        api_base=raw.get("api_base", "http://localhost:8000/v1"),
    )
