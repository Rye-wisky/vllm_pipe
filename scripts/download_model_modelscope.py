from __future__ import annotations

import argparse
from pathlib import Path

from modelscope import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a Hugging Face-compatible model from ModelScope.")
    parser.add_argument(
        "--model-id",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="ModelScope model id.",
    )
    parser.add_argument(
        "--output-dir",
        default="models/Qwen2.5-0.5B-Instruct",
        help="Local directory for the downloaded model files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    model_path = snapshot_download(args.model_id, local_dir=str(output_dir))
    print(model_path)


if __name__ == "__main__":
    main()
