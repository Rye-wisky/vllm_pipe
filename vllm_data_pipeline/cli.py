from __future__ import annotations

import argparse
import asyncio
import json

from .config import load_task_config
from .pipeline import DataProductionPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a vLLM-based data production pipeline.")
    parser.add_argument(
        "--config",
        default="configs/sft_qa_vllm.json",
        help="Path to the task config JSON file.",
    )
    return parser


async def async_main() -> None:
    args = build_parser().parse_args()
    config = load_task_config(args.config)
    pipeline = DataProductionPipeline(config)
    summary = await pipeline.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"dataset: {config.output_path}")
    print(f"metadata: {config.metadata_path}")


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
