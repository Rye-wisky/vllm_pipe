from __future__ import annotations

import asyncio
from pathlib import Path

from .events import EventBus
from .inference import InferenceClient, create_inference_client
from .io import JsonlDatasetWriter, load_seed_records
from .models import DataSample, PromptJob, SampleStatus, TaskConfig
from .processing import OutputParser, create_quality_gate
from .prompting import PromptBuilder


class DataProductionPipeline:
    def __init__(self, config: TaskConfig, inference_client: InferenceClient | None = None) -> None:
        self.config = config
        self.prompt_builder = PromptBuilder(config)
        self.inference_client = inference_client or create_inference_client(config)
        self.parser = OutputParser(config)
        self.quality_gate = create_quality_gate(config)
        self.writer = JsonlDatasetWriter(config.output_path, config.metadata_path)
        self.events = EventBus()

    async def run(self) -> dict[str, int]:
        await self.inference_client.health_check()
        self._prepare_outputs()
        seeds = load_seed_records(self.config.input_path)
        self.events.publish("task_started", task_id=self.config.task_id, seeds=len(seeds))

        jobs = [self.prompt_builder.build(seed) for seed in seeds]
        self.events.publish("prompts_ready", count=len(jobs))

        accepted: list[DataSample] = []
        semaphore = asyncio.Semaphore(self.config.concurrency)
        tasks = [self._process_job(job, semaphore) for job in jobs]
        for result in await asyncio.gather(*tasks):
            if result is not None:
                accepted.append(result)

        stored = self.writer.write_samples(accepted)
        self.events.publish("task_finished", accepted=len(accepted), stored=stored)
        return self.events.summary()

    async def _process_job(self, job: PromptJob, semaphore: asyncio.Semaphore) -> DataSample | None:
        async with semaphore:
            current = job
            while current.retry_count <= self.config.max_retries:
                try:
                    self.events.publish("generation_requested", sample_id=current.sample_id)
                    current.status = SampleStatus.GENERATING
                    generated = await self.inference_client.generate(current)
                    self.events.publish("generation_completed", sample_id=current.sample_id)

                    sample = self.parser.parse(generated)
                    self.events.publish("parse_completed", sample_id=sample.id)

                    processed = self.quality_gate.process(sample)
                    if processed.status == SampleStatus.EVALUATED:
                        self.events.publish(
                            "sample_accepted",
                            sample_id=sample.id,
                            quality_score=processed.quality_score,
                        )
                        sample.metadata["status"] = SampleStatus.STORED.value
                        return sample

                    self.events.publish(
                        "sample_rejected",
                        sample_id=sample.id,
                        reason=processed.reject_reason,
                    )
                    return None
                except Exception as exc:  # noqa: BLE001 - pipeline records per-sample failure.
                    self.events.publish(
                        "sample_failed",
                        sample_id=current.sample_id,
                        retry_count=current.retry_count,
                        error=str(exc),
                    )
                    if current.retry_count >= self.config.max_retries:
                        return None
                    current = PromptJob(
                        task_id=current.task_id,
                        sample_id=current.sample_id,
                        seed=current.seed,
                        prompt=current.prompt,
                        retry_count=current.retry_count + 1,
                    )
        return None

    def _prepare_outputs(self) -> None:
        for path in [Path(self.config.output_path), Path(self.config.metadata_path)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.unlink()
