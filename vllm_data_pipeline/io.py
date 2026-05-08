from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .models import DataSample, SeedRecord


def load_seed_records(path: str | Path) -> list[SeedRecord]:
    records: list[SeedRecord] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for index, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            values: dict[str, Any] = json.loads(line)
            sample_id = str(values.get("id") or f"seed_{index:06d}")
            records.append(SeedRecord(id=sample_id, values=values))
    return records


class JsonlDatasetWriter:
    def __init__(self, output_path: str | Path, metadata_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.metadata_path = Path(metadata_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

    def write_samples(self, samples: Iterable[DataSample]) -> int:
        count = 0
        with self.output_path.open("a", encoding="utf-8") as data_file, self.metadata_path.open(
            "a", encoding="utf-8"
        ) as meta_file:
            for sample in samples:
                data_file.write(
                    json.dumps(
                        {
                            "id": sample.id,
                            "instruction": sample.instruction,
                            "input": sample.input,
                            "output": sample.output,
                            "metadata": sample.metadata,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                meta_file.write(json.dumps(sample.metadata, ensure_ascii=False) + "\n")
                count += 1
        return count
