$ErrorActionPreference = "Stop"

uv venv --python 3.12

Write-Host "Virtual environment is ready: .venv"
Write-Host "Activate it with: . .\.venv\Scripts\Activate.ps1"
Write-Host "This Windows-side environment runs the Pipeline client."
Write-Host "Install and run the vLLM server in WSL2/Linux with the commands in scripts/setup_wsl_vllm.sh."
