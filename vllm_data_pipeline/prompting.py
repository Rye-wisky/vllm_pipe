from __future__ import annotations

from string import Formatter

from .models import PromptJob, SeedRecord, TaskConfig


class PromptBuilder:
    def __init__(self, config: TaskConfig) -> None:
        self.config = config
        self._fields = {
            field_name
            for _, field_name, _, _ in Formatter().parse(config.prompt_template)
            if field_name
        }

    def build(self, seed: SeedRecord) -> PromptJob:
        missing = sorted(field for field in self._fields if field not in seed.values)
        if missing:
            raise ValueError(f"seed {seed.id} missing template fields: {', '.join(missing)}")

        prompt = self.config.prompt_template.format(**seed.values)
        return PromptJob(
            task_id=self.config.task_id,
            sample_id=f"{self.config.task_id}_{seed.id}",
            seed=seed,
            prompt=prompt,
        )
