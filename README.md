# 基于 vLLM 的数据生产 Pipeline 原型

这是一个对应《基于 vLLM 体系结构的数据生产 Pipeline 设计》的代码实现。项目只保留真实 vLLM 推理后端，Pipeline 通过 vLLM 的 OpenAI-compatible API 发送生成请求。

注意：vLLM 官方主要面向 Linux/CUDA 环境。Windows 原生环境通常不能直接运行 vLLM GPU 后端，推荐使用 WSL2 Ubuntu 或 Linux 环境运行。示例配置默认使用较轻量的 `Qwen/Qwen2.5-0.5B-Instruct`，便于课程演示快速启动；显存更充足时可以切换为 `Qwen/Qwen2.5-1.5B-Instruct`。

## 架构对应关系

| 设计模块 | 代码位置 |
| --- | --- |
| Task Manager / 配置 | `vllm_data_pipeline/config.py`、`models.py` |
| Prompt Builder | `vllm_data_pipeline/prompting.py` |
| vLLM Inference Adapter | `vllm_data_pipeline/inference.py` |
| Result Parser / Cleaner / Evaluator | `vllm_data_pipeline/processing.py` |
| Pipeline Orchestrator | `vllm_data_pipeline/pipeline.py` |
| Data Writer / Metadata Store | `vllm_data_pipeline/io.py` |
| Event / Metrics | `vllm_data_pipeline/events.py` |
| CLI | `vllm_data_pipeline/cli.py`、`main.py` |

## Windows 侧：创建 Pipeline 客户端环境

```powershell
uv venv --python 3.12
. .\.venv\Scripts\Activate.ps1
uv pip install -e .
```

也可以直接运行脚本：

```powershell
.\scripts\setup_uv.ps1
```

## WSL2/Linux 侧：创建 vLLM 服务端环境

如果当前机器还没有安装 WSL Ubuntu，先在 PowerShell 中执行：

```powershell
wsl.exe --install Ubuntu
```

安装完成后需要重启 Windows。重启后打开 Ubuntu，完成首次用户初始化，然后进入本项目目录。

在 WSL2 Ubuntu 或 Linux 终端中进入本项目目录，然后执行：

```bash
bash scripts/setup_wsl_vllm.sh
```

该脚本会使用 `uv sync --extra server` 创建 Linux 侧虚拟环境，并安装锁定版本的 `vllm` 服务端依赖。项目将 vLLM 固定为 `0.8.5.post1`，避免安装时解析到更新版本后在 CUDA 工具链上触发源码编译。

## 启动 vLLM 服务

单独开一个终端，启动本地 vLLM OpenAI-compatible 服务。脚本会优先使用 `models/Qwen2.5-0.5B-Instruct`，如果本地不存在，会通过 ModelScope 下载模型，国内网络通常比直接访问 Hugging Face 更稳：

```bash
bash scripts/start_vllm_wsl.sh
```

等服务启动完成后，再回到 Windows PowerShell 运行 Pipeline：

```powershell
.\scripts\run_pipeline.ps1
```

如果在 Linux 侧直接运行 Pipeline，也可以执行：

```bash
uv run python main.py --config configs/sft_qa_vllm.json
```

Pipeline 启动时会先访问 `http://localhost:8000/v1/models` 做健康检查；如果 vLLM 服务没有启动，会直接报错，而不是生成空输出文件。

输出文件：

```text
outputs/sft_dataset_vllm.jsonl
outputs/sft_metadata_vllm.jsonl
```

如果使用其他模型，修改 `configs/sft_qa_vllm.json` 中的 `model_name`，并用环境变量覆盖服务端模型即可：

```bash
MODEL_PATH=models/Qwen2.5-1.5B-Instruct \
SERVED_MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct \
bash scripts/start_vllm_wsl.sh
```

## 数据流

```text
Seed JSONL
  -> Prompt Builder
  -> vLLM Inference Adapter
  -> JSON Parser
  -> Rule Cleaner
  -> Deduplicator
  -> Rule-Based Evaluator
  -> JSONL Writer
```

## 扩展方式

- 新增任务类型：添加新的配置和 Prompt 模板。
- 新增清洗策略：继承 `CleaningStrategy`。
- 新增评估策略：继承 `EvaluationStrategy`。
- 新增输出格式：实现新的 Writer。
