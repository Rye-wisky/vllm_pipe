# 基于 vLLM 体系结构的数据生产 Pipeline 设计

## 1. 引言

### 1.1 项目背景

在大模型训练与应用开发中，高质量数据是影响模型效果的重要因素。无论是 SFT 指令微调数据、偏好数据、评测数据、领域问答数据，还是代码、数学、翻译等专项数据，都需要经历任务规划、Prompt 构造、模型生成、质量评估、去重清洗、格式化存储等过程。

传统的数据生产流程通常依赖人工编写脚本串联各个步骤：一个脚本负责构造 Prompt，一个脚本调用模型 API，一个脚本清洗数据，一个脚本进行评估。这种方式在小规模实验中可行，但当数据规模扩大到几十万、几百万条时，会暴露出明显问题：

1. 模型推理吞吐不足，数据生成速度慢；
2. 批处理任务缺少统一调度，GPU 利用率不稳定；
3. Prompt 模板、采样参数、清洗规则分散在脚本中，难以复用；
4. 数据质量评估和失败重试缺少统一机制；
5. 生成过程缺少可观测性，难以定位瓶颈；
6. 数据版本、任务版本和模型版本之间的关系不清晰。

vLLM 是一个面向大语言模型推理与服务部署的高性能开源系统。它通过 PagedAttention、continuous batching、prefix caching、AsyncLLMEngine、OpenAI-compatible API 等机制，提高了大模型推理吞吐量和服务化能力。因此，本设计以 vLLM 为基础，构建一个面向离线与准实时场景的数据生产 Pipeline，将 vLLM 的高吞吐推理能力与数据工程流水线结合起来。

本系统不限定数据类型。它可以用于生成中文问答数据、英文指令数据、代码题数据、数学推理数据、翻译数据，也可以扩展到藏文 SFT 数据、医学问答、法律案例问答等领域数据。

### 1.2 设计目标

本项目的目标是设计一个“基于 vLLM 的数据生产 Pipeline”，使其能够稳定、高效、可扩展地完成大规模数据生成任务。

设计重点包括：

- 复用 vLLM 的高吞吐推理能力；
- 将数据生成流程拆分为可组合、可替换的阶段；
- 支持异步并发生成、批量任务调度和失败重试；
- 支持 Prompt 模板管理、采样参数管理和数据版本管理；
- 支持生成结果的清洗、去重、质量评估和格式化存储；
- 支持多任务、多数据类型和多模型配置；
- 提供日志、指标和任务状态追踪能力；
- 在体系结构和设计模式层面体现课程要求。

### 1.3 系统功能概述

本系统主要功能可以概括为：

1. 接收数据生产任务，例如生成若干条问答、翻译、代码、数学或领域知识数据；
2. 根据任务类型选择 Prompt 模板和采样参数；
3. 将种子数据、主题、知识片段或任务描述转换为模型请求；
4. 通过 vLLM 执行高并发推理；
5. 对生成结果进行解析、规范化和结构化；
6. 对数据进行规则清洗、重复检测和质量评估；
7. 对低质量数据进行丢弃、修复或重新生成；
8. 将合格数据写入 JSONL、Parquet、数据库或对象存储；
9. 记录任务状态、数据版本、模型版本和生成配置；
10. 输出监控指标，用于观察吞吐量、失败率、质量分布和 GPU 利用情况。

从体系结构角度看，该系统不是简单地调用一次 vLLM API，而是围绕“大规模数据生成生命周期”设计的一套流水线运行时。

------

# 2. 系统需求分析

## 2.1 功能需求

### 2.1.1 数据生产任务管理

系统需要支持用户创建数据生产任务。一个任务至少包含以下信息：

| 字段 | 说明 |
| --- | --- |
| task_id | 任务唯一标识 |
| task_type | 数据类型，例如 QA、translation、code、math、classification |
| model_name | 使用的模型 |
| prompt_template | 使用的 Prompt 模板 |
| sampling_config | temperature、top_p、max_tokens 等采样参数 |
| input_source | 种子数据来源 |
| output_format | 输出格式，例如 SFT JSONL、ShareGPT、Alpaca、Parquet |
| quality_policy | 清洗和评估策略 |
| retry_policy | 失败重试策略 |

任务管理模块需要支持任务创建、启动、暂停、恢复、取消和状态查询。

### 2.1.2 Prompt 构造与模板管理

数据生成的质量很大程度上取决于 Prompt 设计。系统需要提供统一的 Prompt 模板管理能力，将不同任务类型的 Prompt 构造逻辑从推理执行逻辑中分离出来。

例如，问答数据生成模板可以包含：

```text
请根据下面的主题生成一个高质量问答样本。

主题：{topic}
要求：
1. 问题应具体清晰；
2. 回答应准确完整；
3. 输出必须是 JSON 格式，包含 instruction、input、output 三个字段。
```

翻译数据生成模板可以替换为：

```text
请将下面文本翻译为目标语言，并保持原意准确。

源语言：{source_lang}
目标语言：{target_lang}
文本：{text}
```

模板管理模块应支持变量填充、版本控制、模板校验和模板复用。

### 2.1.3 vLLM 推理调用

系统需要使用 vLLM 作为核心推理引擎。根据部署方式不同，可以有两种调用方式：

1. 通过 vLLM OpenAI-compatible API 调用模型；
2. 在 Python 进程中直接使用 `LLM` 或 `AsyncLLMEngine`。

对于大规模数据生成场景，推荐使用异步推理方式。任务调度器将大量生成请求放入队列，vLLM 通过 continuous batching 合并请求，从而提高 GPU 利用率。

### 2.1.4 结果解析与结构化

模型输出通常是自然语言文本，但训练数据需要稳定的结构化格式。系统需要提供结果解析模块，将模型输出转换为标准数据对象。

例如，SFT 数据可以规范化为：

```json
{
  "id": "sample_000001",
  "instruction": "解释什么是 KV Cache。",
  "input": "",
  "output": "KV Cache 是大语言模型推理过程中缓存历史 token 的 Key 和 Value 张量的机制。",
  "metadata": {
    "model": "Qwen",
    "template": "qa_v1",
    "task_id": "task_001"
  }
}
```

如果输出不符合 JSON 格式，解析模块可以触发修复流程或将样本标记为失败。

### 2.1.5 数据清洗与去重

系统需要对生成数据进行基础清洗，包括：

- 删除空输出、过短输出和明显无效输出；
- 检查 JSON 字段是否完整；
- 检查回答是否包含模板残留；
- 过滤包含敏感词或不符合任务要求的样本；
- 对完全重复和高度相似样本进行去重；
- 检测语言是否符合目标任务要求；
- 检测生成内容是否偏离主题。

去重可以采用多级策略：

1. 基于文本哈希的精确去重；
2. 基于 n-gram 或 SimHash 的近似去重；
3. 基于 embedding 的语义去重。

### 2.1.6 数据质量评估

清洗只能发现格式和规则问题，质量评估则关注数据是否真正有用。系统需要支持多种评估方式：

| 评估方式 | 说明 |
| --- | --- |
| 规则评估 | 根据长度、字段、语言、关键词等规则打分 |
| 模型评估 | 使用 LLM-as-a-Judge 判断准确性、完整性和可读性 |
| 分类器评估 | 使用训练好的质量分类器筛选样本 |
| 人工抽检 | 对样本进行抽样导出，供人工复核 |

评估结果需要写入元数据，方便后续筛选。

### 2.1.7 数据存储与版本管理

系统需要支持将数据写入不同后端：

- 本地 JSONL 文件；
- Parquet 文件；
- SQLite / PostgreSQL 等关系数据库；
- MinIO / S3 等对象存储；
- Hugging Face Dataset 格式。

每批数据需要记录生成配置，包括模型版本、Prompt 模板版本、采样参数、清洗规则版本、评估规则版本。这样可以保证数据可追溯。

### 2.1.8 运行监控

系统需要提供运行时监控能力，包括：

- 当前运行任务数；
- 等待生成的请求数；
- 每秒生成样本数；
- 每秒 prompt tokens 和 output tokens；
- 生成成功率；
- 解析失败率；
- 清洗通过率；
- 质量评分分布；
- vLLM GPU cache usage；
- vLLM prefix cache hit rate；
- 请求平均延迟。

监控模块可以通过日志、Prometheus 指标和任务状态表共同实现。

------

## 2.2 非功能需求

| 非功能需求 | 说明 |
| --- | --- |
| 性能 | 能够高吞吐地生成数据，充分利用 vLLM continuous batching |
| 可扩展性 | 支持新增任务类型、Prompt 模板、清洗器、评估器和存储后端 |
| 可维护性 | 模块职责清晰，避免脚本式堆叠 |
| 可复用性 | 同一套 Pipeline 可用于不同语言、领域和数据格式 |
| 可观测性 | 能够追踪任务进度、失败原因、吞吐量和质量指标 |
| 可靠性 | 支持失败重试、断点续跑和幂等写入 |
| 可追溯性 | 每条数据都能追溯到模型、模板、参数和任务版本 |
| 成本效率 | 通过缓存、批处理和去重减少重复推理 |

其中，性能、可扩展性、可靠性和可追溯性是本系统最重要的质量属性。

------

# 3. 架构风格设计

本系统不是单一架构风格，而是多种架构风格的组合。

## 3.1 分层架构

系统整体可以划分为五层：

```text
用户接口层
    -> 任务编排层
    -> 数据处理层
    -> 推理服务层
    -> 存储与监控层
```

各层职责如下：

| 层次 | 主要职责 |
| --- | --- |
| 用户接口层 | 提供 CLI、Web API 或配置文件入口 |
| 任务编排层 | 创建任务、拆分任务、调度请求、处理状态 |
| 数据处理层 | Prompt 构造、输出解析、清洗、去重、评估 |
| 推理服务层 | 封装 vLLM 推理调用 |
| 存储与监控层 | 保存数据、任务状态、日志和指标 |

分层架构的优点是职责清晰。Prompt 模板不直接管理 GPU，清洗模块不关心 vLLM 调度，存储模块也不依赖具体模型实现。

## 3.2 管道-过滤器架构

数据生产天然适合管道-过滤器架构。一个样本从种子输入到最终保存，会经过多个处理阶段：

```text
Seed Input
    -> Prompt Builder
    -> vLLM Generator
    -> Output Parser
    -> Cleaner
    -> Deduplicator
    -> Evaluator
    -> Data Writer
```

每一个阶段都是一个 Filter，阶段之间通过标准数据对象传递。这样可以方便地替换某个阶段，例如把规则评估器换成 LLM 评估器，把 JSONL 存储换成 Parquet 存储。

## 3.3 事件驱动架构

大规模数据生成任务通常包含大量异步事件，例如任务创建、请求生成完成、解析失败、质量不合格、写入成功等。系统可以采用事件驱动方式组织运行流程：

```text
TaskCreated
    -> PromptReady
    -> GenerationRequested
    -> GenerationCompleted
    -> ParseCompleted
    -> CleanCompleted
    -> EvaluationCompleted
    -> SampleStored
```

事件驱动架构有利于异步执行和失败恢复。某个阶段失败时，可以根据事件状态重新投递任务，而不是从头开始整个数据生产流程。

## 3.4 客户端-服务器架构

当 vLLM 以 OpenAI-compatible API Server 形式部署时，Pipeline 系统与 vLLM 构成客户端-服务器关系：

```text
Data Pipeline Client
        -> HTTP / OpenAI-compatible API
        -> vLLM API Server
        -> Engine Core
        -> GPU Worker
```

这种方式的优点是解耦明显，Pipeline 系统不需要直接管理 GPU 进程。缺点是会带来 HTTP 通信开销。对于课程项目或工程原型，这种方式更容易实现和展示。

## 3.5 主从协同架构

在 Pipeline 内部，任务调度器可以看作 Master，各个 Worker 可以看作 Slave：

- Task Scheduler 负责拆分任务和分配工作；
- Generation Worker 负责调用 vLLM；
- Cleaning Worker 负责清洗；
- Evaluation Worker 负责评估；
- Writer Worker 负责写入。

这种结构适合横向扩展。例如，当生成速度很快但评估速度慢时，可以增加 Evaluation Worker 数量。

------

# 4. 总体架构设计

## 4.1 总体架构图

系统总体架构可以抽象为：

```text
+-----------------------------+
| User / Config / CLI / API    |
+-----------------------------+
              |
              v
+-----------------------------+
| Task Manager                 |
| - Task Create / Pause / Resume|
| - Task Metadata              |
| - Data Version               |
+-----------------------------+
              |
              v
+-----------------------------+
| Pipeline Orchestrator        |
| - Task Split                 |
| - Queue Dispatch             |
| - Retry Control              |
| - State Transition           |
+-----------------------------+
              |
              v
+-----------------------------+
| Data Processing Pipeline     |
| - Prompt Builder             |
| - Result Parser              |
| - Cleaner                    |
| - Deduplicator               |
| - Evaluator                  |
+-----------------------------+
              |
              v
+-----------------------------+
| vLLM Inference Adapter       |
| - Async Request              |
| - Sampling Config            |
| - Streaming / Batch Output   |
| - Cache Proxy                |
+-----------------------------+
              |
              v
+-----------------------------+
| vLLM Runtime                 |
| - API Server / AsyncLLMEngine|
| - Scheduler                  |
| - KV Cache Manager           |
| - GPU Worker                 |
+-----------------------------+
              |
              v
+-----------------------------+
| Storage & Observability      |
| - Dataset Store              |
| - Task State DB              |
| - Logs / Metrics             |
+-----------------------------+
```

该架构将 vLLM 作为底层推理运行时，Pipeline 系统作为上层数据生产运行时。两者之间通过 vLLM Inference Adapter 解耦。

------

## 4.2 核心模块说明

| 模块 | 主要职责 |
| --- | --- |
| Task Manager | 管理数据生产任务、任务配置和版本信息 |
| Pipeline Orchestrator | 拆分任务、调度队列、控制重试和状态流转 |
| Seed Loader | 加载主题、知识片段、原始文本或种子问题 |
| Prompt Builder | 根据模板和种子数据构造 Prompt |
| vLLM Inference Adapter | 封装 vLLM API 或 AsyncLLMEngine 调用 |
| Result Parser | 将模型输出解析为结构化样本 |
| Cleaner | 执行格式检查、语言检查、敏感词过滤等规则 |
| Deduplicator | 执行精确去重、近似去重和语义去重 |
| Evaluator | 对数据质量进行规则或模型评估 |
| Data Writer | 将合格数据写入目标存储 |
| Metadata Store | 保存任务、样本、模型、模板和参数元数据 |
| Metrics Collector | 收集吞吐、失败率、质量分布和 vLLM 指标 |

其中，vLLM Inference Adapter 是连接业务 Pipeline 与 vLLM 推理系统的关键模块。它屏蔽了底层是 HTTP 服务、Python SDK 还是 AsyncLLMEngine 的差异。

------

## 4.3 模块协作流程

一次数据生成请求从进入系统到保存，大致经历以下过程：

```text
1. 用户创建数据生产任务
2. Task Manager 保存任务配置和版本信息
3. Pipeline Orchestrator 将任务拆分为多个 Sample Job
4. Seed Loader 读取种子数据
5. Prompt Builder 根据模板生成 Prompt
6. vLLM Inference Adapter 将请求提交给 vLLM
7. vLLM Scheduler 对请求进行 continuous batching
8. GPU Worker 执行模型推理并返回结果
9. Result Parser 解析模型输出
10. Cleaner 对结果进行规则清洗
11. Deduplicator 进行重复检测
12. Evaluator 对样本质量打分
13. Data Writer 保存合格样本
14. Metadata Store 记录样本来源和处理状态
15. Metrics Collector 更新运行指标
```

这个流程体现了两类调度的结合：

- vLLM 内部调度：关注 token 级推理效率、KV Cache 和 GPU 利用率；
- Pipeline 外部调度：关注样本级任务状态、失败重试、清洗评估和数据版本。

------

# 5. 多视图架构设计

## 5.1 逻辑视图

逻辑视图关注系统模块划分：

```text
Data Production Pipeline
├── Interface
│   ├── CLI
│   ├── REST API
│   └── Config Loader
├── Task Management
│   ├── Task Manager
│   ├── Task State Machine
│   └── Metadata Store
├── Pipeline Runtime
│   ├── Pipeline Orchestrator
│   ├── Queue Manager
│   ├── Retry Manager
│   └── Event Bus
├── Data Processing
│   ├── Seed Loader
│   ├── Prompt Builder
│   ├── Result Parser
│   ├── Cleaner
│   ├── Deduplicator
│   └── Evaluator
├── Inference
│   ├── vLLM Inference Adapter
│   ├── Sampling Config Manager
│   ├── Request Cache Proxy
│   └── vLLM Runtime
└── Storage & Observability
    ├── Dataset Writer
    ├── Dataset Version Manager
    ├── Logger
    └── Metrics Collector
```

逻辑上，系统的核心不是某个单独生成脚本，而是围绕“样本生产生命周期”组织的一组可复用模块。

------

## 5.2 进程视图

在一个典型部署中，系统可以拆分为多个进程：

```text
Pipeline API / CLI Process
        |
        v
Task Scheduler Process
        |
        +----------------------+
        |                      |
        v                      v
Generation Worker         Cleaning Worker
        |                      |
        v                      v
vLLM API Server           Evaluation Worker
        |
        v
Engine Core Process
        |
        v
GPU Worker Processes
```

如果使用 vLLM 的 OpenAI-compatible API，Pipeline 进程与 vLLM 进程可以独立部署。如果使用 `AsyncLLMEngine`，Generation Worker 可以在同一 Python 服务中直接管理异步推理。

进程划分的优点是各模块可以独立扩缩容。例如，生成阶段依赖 GPU，清洗和去重阶段主要依赖 CPU，评估阶段可能再次依赖 LLM。将这些阶段拆分为不同 Worker 有利于资源隔离。

------

## 5.3 数据流视图

### 5.3.1 样本生成数据流

```text
Seed Data
    -> Prompt Variables
    -> Prompt Text
    -> vLLM Request
    -> Raw Model Output
    -> Parsed Sample
    -> Clean Sample
    -> Scored Sample
    -> Stored Dataset Record
```

样本数据在流水线中不断增加元数据。最终保存的数据不仅包含 instruction、input、output，也包含生成过程信息。

### 5.3.2 元数据流

```text
Task Config
    -> Template Version
    -> Model Version
    -> Sampling Config
    -> Cleaning Policy
    -> Evaluation Policy
    -> Dataset Version
```

元数据流用于保证数据可追溯。当某批数据质量出现问题时，可以定位到具体模型、模板或参数配置。

### 5.3.3 失败处理数据流

```text
Failed Sample
    -> Failure Reason
    -> Retry Policy
    -> Repair Prompt / Regenerate
    -> Re-parse / Re-clean / Re-evaluate
    -> Store or Drop
```

失败处理不应简单终止任务，而应根据失败类型执行不同策略。例如，JSON 解析失败可以尝试修复，内容质量过低可以重新生成，敏感内容命中则直接丢弃。

------

## 5.4 部署视图

### 5.4.1 单机开发部署

适合课程展示、原型开发和小规模实验：

```text
Single Machine
├── Pipeline CLI / API
├── SQLite Metadata DB
├── Local JSONL Dataset
└── vLLM Runtime on GPU 0
```

这种部署方式简单，便于演示完整流程。

### 5.4.2 单节点多 GPU 部署

适合中等规模数据生成：

```text
Single GPU Node
├── Pipeline Scheduler
├── Generation Workers
├── Cleaning / Evaluation Workers
├── PostgreSQL / Redis
└── vLLM Runtime
    ├── Engine Core
    ├── GPU Worker 0
    ├── GPU Worker 1
    ├── GPU Worker 2
    └── GPU Worker 3
```

vLLM 可以使用 tensor parallel 或 data parallel 提高吞吐。Pipeline 侧通过任务队列持续投递请求。

### 5.4.3 多节点集群部署

适合大规模数据生产：

```text
Controller Node
├── Pipeline API
├── Task Scheduler
├── Metadata DB
└── Monitoring

GPU Node Group
├── vLLM Instance 1
├── vLLM Instance 2
└── vLLM Instance N

CPU Worker Group
├── Cleaning Workers
├── Dedup Workers
└── Evaluation Workers

Storage
├── Object Store
└── Dataset Registry
```

在多节点场景中，可以部署多个 vLLM 实例，由 Inference Adapter 根据负载、模型类型和任务类型进行路由。

------

# 6. 关键机制设计

## 6.1 基于 vLLM 的异步生成机制

数据生产任务通常包含大量独立样本，非常适合并发生成。Pipeline Orchestrator 不应同步等待每条样本完成，而应将请求异步投递给 vLLM。

基本流程如下：

```text
1. 从任务队列中取出若干 Sample Job
2. 为每个 Sample Job 构造 Prompt
3. 异步提交给 vLLM
4. vLLM 通过 continuous batching 合并执行
5. 收到输出后触发后处理事件
```

vLLM 内部负责 token 级调度，Pipeline 外部负责样本级状态管理。这样既能利用 vLLM 的吞吐优势，也能保持数据生产流程的可控性。

## 6.2 Prompt Prefix 复用机制

许多数据生成任务共享相同的 system prompt 和任务说明。例如，同一批 SFT 数据可能都使用相同的格式要求，只是主题不同。

```text
共享前缀：
你是一个高质量数据生成助手。请严格输出 JSON。

变化部分：
主题：{topic}
```

这种场景适合利用 vLLM 的 prefix caching。Pipeline 在设计 Prompt 模板时，应尽量将稳定的 system prompt 放在前部，将变化字段放在后部，从而提高 prefix cache 命中率。

该机制的收益包括：

1. 减少重复 prefill 计算；
2. 提高大批量生成吞吐；
3. 降低相同任务模板下的生成成本；
4. 使 Prompt 模板设计与推理性能优化产生关联。

## 6.3 请求缓存代理机制

除了 vLLM 的 KV Cache，Pipeline 层也可以增加请求级缓存。对于完全相同的 Prompt 和采样参数，如果任务允许复用历史结果，可以直接返回已有结果。

缓存键可以设计为：

```text
hash(model_name + template_version + sampling_config + prompt_text)
```

缓存命中时，系统跳过 vLLM 推理，直接进入解析和清洗阶段。该机制适合以下场景：

- 调试阶段反复运行相同任务；
- 任务失败后断点续跑；
- 多个数据版本复用同一批原始生成结果；
- 人工修正规则后重新清洗已有输出。

需要注意的是，如果采样参数包含随机性，缓存策略必须记录 seed 或明确标记结果是历史样本。

## 6.4 质量门控机制

数据生产 Pipeline 需要在多个阶段设置质量门控：

```text
Raw Output
    -> Format Gate
    -> Rule Gate
    -> Dedup Gate
    -> Quality Score Gate
    -> Storage Gate
```

每个 Gate 可以返回三种结果：

| 结果 | 含义 |
| --- | --- |
| pass | 样本通过，进入下一阶段 |
| retry | 样本可修复或重新生成 |
| reject | 样本不可用，直接丢弃 |

例如，JSON 格式错误可以触发 retry；与已有样本高度重复可以触发 reject；回答略短但可读性较好可以降低质量分而不是直接丢弃。

## 6.5 失败重试与断点续跑

大规模生成任务不可避免会出现失败，例如 API 超时、模型输出格式错误、清洗不通过、写入失败等。系统需要提供可恢复机制。

任务状态可以设计为：

```text
PENDING
    -> PROMPT_READY
    -> GENERATING
    -> GENERATED
    -> PARSED
    -> CLEANED
    -> EVALUATED
    -> STORED
    -> FAILED / REJECTED
```

每个样本的状态都保存到 Metadata Store。任务中断后，系统只需要继续处理未完成或可重试的样本，而不是重新生成全部数据。

## 6.6 数据版本管理机制

每一批生成数据都应形成明确的数据版本。版本信息包括：

```text
dataset_version:
  name: qa_sft_v1
  model: Qwen / Llama / other
  prompt_template: qa_template_v3
  sampling_config: temp0.7_top_p0.9
  cleaner: cleaner_v2
  evaluator: judge_v1
  created_at: timestamp
```

数据版本管理的价值在于：

1. 可以复现实验；
2. 可以比较不同模板或模型生成的数据质量；
3. 可以定位问题数据来源；
4. 可以支持后续模型训练的可追溯性。

------

# 7. 设计模式应用

## 7.1 模板方法模式

不同数据类型的生成流程高度相似，通常都包含“构造 Prompt -> 调用模型 -> 解析输出 -> 清洗 -> 评估 -> 保存”。因此可以使用模板方法模式定义统一的数据生产骨架。

```text
BaseGenerationPipeline
├── build_prompt()
├── generate()
├── parse_output()
├── clean()
├── evaluate()
└── write()
```

对于 QA、翻译、代码、数学等任务，只需要重写部分步骤：

- QA 任务重写 Prompt 模板和解析规则；
- 翻译任务重写语言检测和双语字段解析；
- 代码任务重写代码块提取和单元测试规则；
- 数学任务重写推理过程和答案格式校验。

该模式提高了流程复用性，也符合课程中“基于设计模式进行系统设计”的要求。

## 7.2 策略模式

系统中存在大量可替换策略，例如采样策略、清洗策略、去重策略和评估策略。可以使用策略模式将这些变化点抽象出来。

```text
CleaningStrategy
├── BasicRuleCleaner
├── LanguageCleaner
├── SafetyCleaner
└── DomainCleaner

EvaluationStrategy
├── RuleBasedEvaluator
├── LLMJudgeEvaluator
├── ClassifierEvaluator
└── HumanReviewSampler
```

通过策略模式，系统可以在不修改主流程的情况下扩展新的数据质量控制方法。

## 7.3 代理模式

vLLM Inference Adapter 可以看作 vLLM 的代理。Pipeline 不直接依赖 vLLM 的具体调用方式，而是通过统一接口访问推理能力。

代理层可以增加额外能力：

- 请求缓存；
- 负载均衡；
- 超时控制；
- 失败重试；
- 采样参数校验；
- 指标统计；
- 多 vLLM 实例路由。

例如，Pipeline 调用的是：

```text
InferenceClient.generate(prompt, sampling_config)
```

至于底层是 HTTP API、AsyncLLMEngine 还是多个 vLLM 服务实例，由代理层决定。

## 7.4 组合模式

复杂数据任务可以由多个子任务组合而成。例如，生成一条高质量问答数据可能包含：

```text
主题扩展
    -> 问题生成
    -> 答案生成
    -> 反向验证
    -> 质量打分
```

这些子任务可以被抽象为统一的 Pipeline Node，再组合成复杂生成链。

```text
CompositePipeline
├── TopicExpansionNode
├── QuestionGenerationNode
├── AnswerGenerationNode
├── VerificationNode
└── ScoringNode
```

组合模式使系统能够从简单的单步生成扩展到多步数据合成。

## 7.5 观察者模式

任务运行过程中会产生大量状态变化。Metrics Collector、Logger 和 Dashboard 都需要感知这些变化，但它们不应与业务流程强耦合。

可以使用观察者模式：

```text
Pipeline Event
    -> Logger Observer
    -> Metrics Observer
    -> Task State Observer
    -> Alert Observer
```

当样本生成完成、解析失败或质量不合格时，系统发布事件，观察者分别更新日志、指标和任务状态。

## 7.6 工厂模式

系统需要根据配置创建不同类型的组件，例如不同任务 Pipeline、清洗器、评估器和存储器。可以使用工厂模式：

```text
PipelineFactory.create(task_type)
CleanerFactory.create(cleaner_name)
EvaluatorFactory.create(evaluator_name)
WriterFactory.create(output_format)
```

工厂模式可以减少大量 `if-else` 判断，使新增任务类型更加清晰。

------

# 8. 质量属性分析

## 8.1 性能

系统性能主要来自两方面：

第一，推理层复用 vLLM 的高吞吐能力。vLLM 的 continuous batching 可以动态合并多个请求，PagedAttention 可以提高 KV Cache 显存利用率，prefix caching 可以减少共享前缀的重复计算。

第二，Pipeline 层采用异步任务队列，使 Prompt 构造、模型生成、清洗评估和存储写入能够流水线化执行。GPU 执行生成时，CPU Worker 可以同时处理上一批结果，从而提高整体吞吐。

性能瓶颈可能出现在以下位置：

| 瓶颈位置 | 表现 | 优化方式 |
| --- | --- | --- |
| vLLM 推理 | tokens/s 低 | 增加 batch、优化模型、使用多 GPU |
| Prompt 构造 | CPU 队列堆积 | 模板预编译、批量构造 |
| 输出解析 | JSON 失败率高 | 强化输出约束、增加修复 Prompt |
| 质量评估 | 评估速度慢 | 使用规则预筛，减少 LLM Judge 调用 |
| 存储写入 | 写入延迟高 | 批量写入、异步写入 |

## 8.2 可扩展性

系统可扩展性体现在三个层面：

1. 任务类型扩展：新增 Prompt 模板、解析器和质量策略即可支持新数据类型；
2. 推理能力扩展：可以增加 vLLM 实例或使用多 GPU 部署；
3. 处理阶段扩展：可以新增翻译、改写、反向验证、事实核查等 Pipeline Node。

这种扩展方式比单脚本生成更适合长期维护。

## 8.3 可靠性

系统通过以下机制提高可靠性：

- 样本级状态机；
- 失败原因记录；
- 最大重试次数；
- 幂等写入；
- 请求缓存；
- 断点续跑；
- 任务级和样本级日志。

当某个样本失败时，不影响整个任务继续运行。当系统中断后，可以从 Metadata Store 中恢复状态。

## 8.4 可维护性

系统将数据生产流程拆分为明确模块：

- Prompt Builder 负责输入构造；
- Inference Adapter 负责模型调用；
- Parser 负责结构化；
- Cleaner 负责规则过滤；
- Evaluator 负责质量判断；
- Writer 负责存储。

这种划分避免了一个脚本同时处理模板、推理、清洗、存储和日志的问题。模块边界越清晰，后续替换模型、修改模板和新增数据格式的成本越低。

## 8.5 可观测性

系统需要同时观察 Pipeline 指标和 vLLM 指标。

Pipeline 侧指标包括：

| 指标 | 说明 |
| --- | --- |
| generated_samples_total | 已生成样本数 |
| stored_samples_total | 已保存合格样本数 |
| parse_fail_rate | 解析失败率 |
| clean_pass_rate | 清洗通过率 |
| avg_quality_score | 平均质量分 |
| retry_count | 重试次数 |
| task_progress | 任务进度 |

vLLM 侧指标包括：

| 指标 | 说明 |
| --- | --- |
| prompt tokens/s | prefill 吞吐 |
| generation tokens/s | decode 吞吐 |
| running requests | 当前运行请求数 |
| waiting requests | 等待调度请求数 |
| GPU cache usage | KV Cache 使用率 |
| prefix cache hit rate | prefix cache 命中率 |

通过两类指标结合，可以判断瓶颈在数据处理侧还是模型推理侧。

## 8.6 可追溯性

每条样本都需要包含元数据，例如：

```json
{
  "task_id": "task_001",
  "sample_id": "sample_000001",
  "model": "Qwen",
  "template_version": "qa_template_v3",
  "sampling_config": "temp0.7_top_p0.9",
  "cleaner_version": "cleaner_v2",
  "evaluator_version": "judge_v1",
  "quality_score": 0.86
}
```

可追溯性对于课程项目展示也很重要，因为它能说明系统不是一次性脚本，而是具有工程化数据生产能力的系统。

------

# 9. 示例场景：SFT 数据生成 Pipeline

为了说明该架构如何落地，可以以 SFT 数据生成为例。

## 9.1 输入

输入可以是一批主题：

```json
[
  {"topic": "KV Cache 的作用"},
  {"topic": "连续批处理的优势"},
  {"topic": "软件体系结构中的分层架构"}
]
```

## 9.2 Prompt 模板

```text
请根据给定主题生成一条高质量 SFT 数据。

主题：{topic}

要求：
1. instruction 是用户可能提出的问题；
2. input 可以为空字符串；
3. output 应准确、完整、适合用于模型微调；
4. 必须输出 JSON，不要输出额外解释。

输出格式：
{
  "instruction": "...",
  "input": "",
  "output": "..."
}
```

## 9.3 生成流程

```text
Topic
    -> Prompt Builder
    -> vLLM Generate
    -> JSON Parser
    -> Length Cleaner
    -> Duplicate Checker
    -> LLM Judge Evaluator
    -> JSONL Writer
```

## 9.4 输出样例

```json
{
  "id": "sft_000001",
  "instruction": "什么是大语言模型推理中的 KV Cache？",
  "input": "",
  "output": "KV Cache 是在 Transformer 解码过程中缓存历史 token 的 Key 和 Value 张量的机制。它可以避免每次生成新 token 时重复计算全部历史上下文，从而降低推理开销并提升生成速度。",
  "metadata": {
    "task_id": "sft_task_001",
    "topic": "KV Cache 的作用",
    "model": "Qwen",
    "template_version": "sft_qa_v1",
    "quality_score": 0.91
  }
}
```

这个示例也可以自然替换成藏文 SFT 数据生成。只需要更换种子数据、Prompt 模板、语言检测器和质量评估规则，底层 Pipeline 结构不需要改变。

------

# 10. 架构优点与风险

## 10.1 架构优点

### 10.1.1 充分利用 vLLM 推理性能

系统将大规模数据生成请求交给 vLLM 处理，利用 continuous batching、KV Cache 管理和 prefix caching 提高吞吐。相比逐条调用普通模型接口，这种方式更适合批量数据生产。

### 10.1.2 数据生产流程模块化

Prompt 构造、模型生成、解析、清洗、去重、评估和存储被拆分为独立模块。每个模块可以单独替换和测试。

### 10.1.3 支持多类型数据生成

系统不绑定某一种数据类型。通过模板方法、策略模式和工厂模式，可以扩展 QA、翻译、代码、数学、领域知识等多种数据生产任务。

### 10.1.4 具备工程化数据治理能力

系统记录任务版本、模板版本、模型版本、采样参数和质量评分，使生成数据可追溯、可复现、可比较。

### 10.1.5 适合课程项目展示

该设计同时体现体系结构分析和设计模式应用：分层架构、管道-过滤器架构、事件驱动架构、客户端-服务器架构，以及模板方法、策略、代理、组合、观察者和工厂模式。

------

## 10.2 架构风险与不足

### 10.2.1 系统复杂度高于简单脚本

相比单个生成脚本，Pipeline 架构引入了任务管理、状态机、队列、元数据和监控模块。对于小规模数据生成，这种设计可能显得较重。

### 10.2.2 数据质量仍依赖模型能力

vLLM 能提高推理效率，但不能保证生成内容一定高质量。数据质量仍然取决于基础模型、Prompt 模板、清洗规则和评估策略。

### 10.2.3 LLM 评估成本较高

如果所有样本都使用 LLM-as-a-Judge 评估，会增加推理成本。实际系统中应采用“规则预筛 + 抽样评估 + 重点样本 LLM 评估”的组合方式。

### 10.2.4 去重与质量评估存在误判

规则去重可能漏掉语义重复，embedding 去重可能误删相似但有价值的样本。质量评估也可能受到评估模型偏差影响。

### 10.2.5 vLLM 部署依赖硬件资源

大模型推理需要 GPU 资源。多 GPU 或多节点部署会引入环境一致性、显存配置、网络通信和监控运维问题。

------

# 11. 总结

本文设计了一个基于 vLLM 体系结构的数据生产 Pipeline。该系统以 vLLM 作为高性能推理运行时，以 Pipeline Orchestrator 作为数据生产调度核心，以 Prompt Builder、Result Parser、Cleaner、Deduplicator、Evaluator 和 Data Writer 组成完整的数据处理链路。

从体系结构角度看，该系统采用了分层架构、管道-过滤器架构、事件驱动架构、客户端-服务器架构和主从协同架构的组合。其核心结构可以概括为：

```text
Task Manager
    -> Pipeline Orchestrator
    -> Prompt Builder
    -> vLLM Inference Adapter
    -> vLLM Runtime
    -> Parser / Cleaner / Evaluator
    -> Dataset Storage
```

从设计模式角度看，系统使用模板方法模式定义统一生成流程，使用策略模式扩展清洗和评估策略，使用代理模式封装 vLLM 调用，使用组合模式构建复杂生成链，使用观察者模式收集事件和指标，使用工厂模式创建不同任务组件。

该设计的价值在于：它不是简单地“调用大模型生成数据”，而是将 vLLM 的高吞吐推理能力与工程化数据生产流程结合起来，形成一个可扩展、可追溯、可监控、可复用的数据生产系统。它既可以服务于通用 SFT 数据生成，也可以扩展到藏文、代码、数学、翻译、领域问答等多种数据生产场景。
