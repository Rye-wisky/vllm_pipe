$ErrorActionPreference = "Stop"

. .\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"

python main.py --config configs/sft_qa_vllm.json
