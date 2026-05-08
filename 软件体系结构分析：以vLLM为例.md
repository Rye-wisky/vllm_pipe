# 软件体系结构分析：以vLLM为例

## 1. 引言

### 1.1 项目背景

vLLM 是一个面向大语言模型推理与服务部署的开源系统。它的核心目标是让大语言模型推理过程具有更高吞吐量、更好的显存利用率和更方便的服务化部署能力。官方 README 将 vLLM 定位为一个用于 LLM inference and serving 的快速、易用库，并强调它支持 PagedAttention、continuous batching、chunked prefill、prefix caching、量化、推测解码、OpenAI-compatible API、Tensor/Pipeline/Data/Expert/Context Parallelism 等能力。

随着大模型参数规模和上下文长度不断增加，LLM 在线服务面临几个典型问题：模型权重占用显存大、KV Cache 随请求长度动态增长、不同请求长度差异大、GPU 容易因为请求调度不合理而利用率不足。vLLM 的体系结构正是围绕这些推理服务瓶颈展开设计的。

### 1.2 分析目的

本报告从软件体系结构角度分析 vLLM 的整体设计，包括其功能需求、非功能需求、架构风格、核心模块、多视图结构、关键机制、质量属性、优点、不足和改进建议。

分析重点包括：

- API Server
- LLM Engine / AsyncLLMEngine
- Engine Core
- Scheduler
- KV Cache Manager
- PagedAttention
- GPU Worker
- 分布式部署
- 性能与可扩展性设计

### 1.3 项目功能概述

vLLM 的主要功能可以概括为：

1. 加载 Hugging Face 等来源的大语言模型；
2. 提供离线批量推理和在线服务推理；
3. 提供 OpenAI-compatible API Server；
4. 支持流式输出；
5. 支持多请求连续批处理；
6. 支持 KV Cache 高效管理；
7. 支持 prefix caching；
8. 支持量化、LoRA、结构化输出、工具调用等功能；
9. 支持多 GPU、多节点、MoE 等复杂部署方式；
10. 提供 Prometheus metrics 等生产监控能力。

vLLM 支持 200 多种 Hugging Face 模型架构，包括 decoder-only LLM、MoE 模型、hybrid attention/state-space model、多模态模型、embedding/retrieval 模型以及 reward/classification 模型。

------

# 2. 系统需求分析

## 2.1 功能需求

从体系结构角度看，vLLM 需要满足以下功能需求。

### 2.1.1 模型加载与执行

vLLM 需要能够加载不同结构的大语言模型，并在 GPU 或其他硬件后端上执行模型 forward。由于不同模型可能具有不同 attention 结构、MoE 结构、量化格式和 tokenizer 逻辑，因此系统需要具备较强的模型适配能力。

### 2.1.2 在线推理服务

vLLM 需要提供服务化接口，使外部应用可以通过 HTTP 请求访问模型。官方架构文档说明，API Server 负责处理 HTTP 请求，例如 OpenAI-compatible API，并进行 tokenization、多模态数据加载和结果流式返回。

### 2.1.3 请求调度

LLM 推理请求通常包含 prefill 阶段和 decode 阶段。系统需要根据请求队列、token budget、KV Cache 状态和 GPU 资源情况决定每一轮执行哪些请求。vLLM V1 的统一调度器将 prompt token 和 output token 以类似方式处理，并通过动态分配 token budget 支持 chunked prefill、prefix caching 和 speculative decoding。

### 2.1.4 KV Cache 管理

大模型推理过程中，KV Cache 是显存占用的主要来源之一。系统需要支持 KV Cache 的分配、复用、释放和驱逐，避免显存碎片和重复计算。

### 2.1.5 分布式部署

当模型无法放入单张 GPU，或者需要更高吞吐量时，系统需要支持多 GPU 和多节点部署。官方文档说明，vLLM 支持 tensor parallel 和 pipeline parallel，单节点默认使用 Python multiprocessing，多节点默认使用 Ray。

### 2.1.6 运行监控

生产环境中需要持续监控请求数量、吞吐量、延迟、GPU cache 使用率和 prefix cache 命中率。vLLM 支持通过日志和 Prometheus `/metrics` endpoint 输出相关指标。

------

## 2.2 非功能需求

vLLM 最重要的非功能需求包括：

| 非功能需求 | 说明                                           |
| ---------- | ---------------------------------------------- |
| 性能       | 高吞吐、低延迟、高 GPU 利用率                  |
| 显存效率   | 减少 KV Cache 显存浪费，提高可并发请求数量     |
| 可扩展性   | 支持单 GPU、多 GPU、多节点、MoE 等部署         |
| 可维护性   | 模块边界清晰，方便扩展模型、调度、后端和内核   |
| 可观测性   | 支持日志、Prometheus、延迟和吞吐指标           |
| 易用性     | 提供 OpenAI-compatible API，方便接入现有应用   |
| 可移植性   | 支持 NVIDIA GPU、AMD GPU、CPU 以及多种硬件插件 |

其中，**性能、显存效率和可扩展性** 是 vLLM 架构设计的核心质量属性。

------

# 3. 架构风格分析

vLLM 不是单一架构风格，而是多种架构风格的组合。

## 3.1 分层架构

vLLM 整体可以看作四层：

```text
应用层 / Client
    ↓
接口接入层：API Server
    ↓
推理引擎层：LLMEngine / Engine Core / Scheduler
    ↓
执行层：GPU Worker / Model Runner / Attention Kernel
    ↓
硬件层：GPU / CPU / 分布式集群
```

分层架构的优点是职责清晰。API Server 不直接管理 GPU 显存，GPU Worker 不直接处理 HTTP 协议，Scheduler 不直接暴露外部接口。

## 3.2 客户端-服务器架构

vLLM 的在线 serving 模式是典型客户端-服务器架构。客户端通过 HTTP API 发送请求，vLLM API Server 接收请求、调用推理引擎，并把生成结果返回给客户端。

## 3.3 主从协同架构

vLLM 的运行时结构具有明显的主从协同特征：

- Engine Core 是控制中心；
- Scheduler 决定请求执行顺序；
- KV Cache Manager 管理显存缓存资源；
- GPU Worker 负责实际模型执行。

具体来说，Engine Core 负责运行 scheduler、管理 KV cache，并协调 GPU workers；每个 GPU 由独立 worker process 管理，worker 负责加载模型权重、执行 forward pass 和管理 GPU memory。

## 3.4 异步事件驱动架构

在线推理场景下，请求是持续不断到达的。vLLM 使用异步引擎处理并发请求。`AsyncLLMEngine` 是 `LLMEngine` 的异步包装器，使用 `asyncio` 创建后台循环，用于处理在线服务中的并发请求和流式输出。

## 3.5 分布式架构

当模型较大或请求量较高时，vLLM 可以通过 tensor parallel、pipeline parallel、data parallel、expert parallel 等方式扩展到多 GPU 或多节点。官方文档建议，单节点多 GPU 可使用 tensor parallel，多节点多 GPU 可组合 tensor parallel 和 pipeline parallel。

------

# 4. 总体架构设计

## 4.1 总体架构图

vLLM 的核心体系结构可以抽象为：

```text
Client / Application / SDK
          |
          v
+-----------------------------+
| OpenAI-Compatible API Server |
| - HTTP Request Handling      |
| - Tokenization               |
| - Multi-modal Input Loading  |
| - Streaming Output           |
+-----------------------------+
          |
          | ZMQ / IPC
          v
+-----------------------------+
| Engine Core                  |
| - Scheduler                  |
| - KV Cache Manager           |
| - Request State Management   |
| - Worker Coordination        |
+-----------------------------+
          |
          v
+-----------------------------+
| GPU Worker Processes         |
| - Model Weights              |
| - Forward Pass               |
| - GPU Memory Management      |
| - Attention / MoE Kernels    |
+-----------------------------+
          |
          v
GPU / CPU / Distributed Runtime
```

API Server 通过 ZMQ sockets 与 Engine Core 进程通信；Engine Core 运行调度器、管理 KV Cache，并持续调度请求；GPU Worker 则负责模型权重加载、forward pass 和 GPU memory 管理。

------

## 4.2 核心模块说明

| 模块             | 主要职责                                                     |
| ---------------- | ------------------------------------------------------------ |
| API Server       | 接收外部 HTTP 请求，提供 OpenAI-compatible API，处理输入和流式输出 |
| LLMEngine        | 核心推理引擎，负责输入处理、调度、模型执行和输出处理         |
| AsyncLLMEngine   | 面向在线服务的异步引擎，支持并发请求和流式返回               |
| Engine Core      | 调度请求、管理 KV Cache、协调 GPU Worker                     |
| Scheduler        | 决定每一轮推理执行哪些请求和 token                           |
| KV Cache Manager | 分配、复用、释放和驱逐 KV Cache block                        |
| GPU Worker       | 加载模型权重，执行模型 forward，管理 GPU 显存                |
| Attention Kernel | 实现高性能 attention 计算，包括 paged KV cache 访问          |
| Metrics          | 输出运行状态、吞吐、延迟、cache 使用率等指标                 |

其中，`LLMEngine` 负责 input processing、scheduling、model execution 和 output processing，是 vLLM 的核心组件。

------

## 4.3 模块协作关系

一个请求从进入系统到返回结果，大致经过以下过程：

```text
1. 用户请求进入 API Server
2. API Server 解析请求并进行 tokenization
3. 请求被发送到 Engine Core
4. Scheduler 决定该请求是否进入本轮执行
5. KV Cache Manager 分配或复用 KV Cache block
6. GPU Worker 执行模型 forward
7. Sampler 根据 logits 生成下一个 token
8. 输出 token 返回 API Server
9. API Server 将结果流式或一次性返回用户
10. 请求完成后释放或缓存相关 KV block
```

这个流程体现了 vLLM 的核心设计思想：外部服务逻辑、请求调度逻辑、显存缓存逻辑和 GPU 执行逻辑相互分离。

------

# 5. 多视图架构分析

## 5.1 逻辑视图

逻辑视图关注系统的模块划分。vLLM 可以按功能划分为以下逻辑模块：

```text
vLLM
├── EntryPoints / API Server
│   └── OpenAI-compatible API
│
├── Engine
│   ├── LLMEngine
│   ├── AsyncLLMEngine
│   └── Engine Core
│
├── Core Scheduling
│   ├── Scheduler
│   ├── Request Queue
│   └── Token Budget Management
│
├── KV Cache System
│   ├── KV Cache Manager
│   ├── Block Pool
│   ├── Prefix Cache
│   └── Eviction Policy
│
├── Model Execution
│   ├── GPU Worker
│   ├── Model Runner
│   ├── Attention Backend
│   └── Custom Kernels
│
├── Distributed Runtime
│   ├── Tensor Parallel
│   ├── Pipeline Parallel
│   ├── Data Parallel
│   └── Ray / Multiprocessing
│
└── Observability
    ├── Logging Metrics
    └── Prometheus Metrics
```

逻辑上，vLLM 的核心不是某一个模型，而是一个围绕模型推理生命周期构建的服务运行时。

------

## 5.2 进程视图

vLLM V1 采用多进程设计。官方文档给出的进程结构包括：

- API Server Process
- Engine Core Process
- GPU Worker Processes
- Data Parallel 场景下的 DP Coordinator Process

对于 `N` 张 GPU、`TP` tensor parallel size、`DP` data parallel size、`A` API Server count，进程数量大致为：

```text
API Server: A
Engine Core: DP
GPU Worker: N = DP × PP × TP
DP Coordinator: DP > 1 时额外 1 个
```

例如，官方文档给出一个 4 GPU 单节点 `vllm serve -tp=4` 部署，包含 1 个 API Server、1 个 Engine Core 和 4 个 GPU Workers，总共 6 个进程。

进程视图可以表示为：

```text
API Server Process
        |
        | ZMQ
        v
Engine Core Process
        |
        +--------------------+
        |                    |
        v                    v
GPU Worker 0          GPU Worker 1
GPU Worker 2          GPU Worker 3
```

这种结构的优点是职责隔离清晰，缺点是会带来进程通信开销，并且对 CPU 资源有一定要求。

------

## 5.3 数据流视图

vLLM 的核心数据流可以分为三类：请求数据流、模型执行数据流和 KV Cache 数据流。

### 5.3.1 请求数据流

```text
Prompt / Chat Messages
        ↓
Tokenizer
        ↓
Token IDs
        ↓
Request Object
        ↓
Scheduler Queue
        ↓
Model Forward
        ↓
Logits
        ↓
Sampler
        ↓
Output Token IDs
        ↓
Detokenizer
        ↓
Text Response
```

请求数据从自然语言输入变成 token IDs，再经过调度和模型执行，最终被采样器转换为输出 token，并由 detokenizer 还原为文本。

### 5.3.2 KV Cache 数据流

```text
Input Tokens
    ↓
Attention Layer 计算 Key / Value
    ↓
KV Cache Manager 分配 block
    ↓
K/V 写入 GPU cache block
    ↓
后续 decode 阶段复用历史 K/V
    ↓
请求完成后释放或保留用于 prefix caching
```

KV Cache 是 vLLM 中最关键的数据结构之一。PagedAttention 论文指出，LLM serving 中 KV Cache 巨大且动态增长，如果管理不当会产生显存碎片和重复存储，限制 batch size；PagedAttention 借鉴操作系统分页思想，将 KV Cache 划分并管理为 block，从而减少浪费并支持共享。

------

## 5.4 部署视图

### 5.4.1 单 GPU 部署

如果模型可以放入单张 GPU，vLLM 可以以最简单方式运行：

```text
Client
  ↓
vLLM API Server
  ↓
Engine Core
  ↓
GPU Worker on GPU 0
```

这种方式部署简单，适合小模型、开发测试和低并发场景。

### 5.4.2 单节点多 GPU 部署

当模型无法放入单张 GPU，但可以放入单节点多张 GPU 时，可以使用 tensor parallel：

```text
Client
  ↓
API Server
  ↓
Engine Core
  ↓
GPU Worker 0  GPU Worker 1  GPU Worker 2  GPU Worker 3
      \            |             |            /
             Tensor Parallel Group
```

官方文档建议，在单节点多 GPU 场景下，如果模型太大但可以放入单节点多卡，可以设置 `tensor_parallel_size`，例如 4 GPU 节点设置 `tensor_parallel_size=4`。

### 5.4.3 多节点多 GPU 部署

当模型无法放入单节点时，可以组合 tensor parallel 和 pipeline parallel：

```text
Node 1:
  API Server / Engine Core
  GPU 0 ... GPU 7  ← Tensor Parallel

Node 2:
  GPU 8 ... GPU 15 ← Tensor Parallel

Pipeline Parallel across nodes
Ray / Multiprocessing Runtime
```

官方文档建议，常见做法是 tensor parallel size 设为每个节点的 GPU 数量，pipeline parallel size 设为节点数量。例如 2 个节点、每个节点 8 张 GPU，可以设置 `tensor_parallel_size=8` 和 `pipeline_parallel_size=2`。

------

# 6. 关键机制分析

## 6.1 PagedAttention

PagedAttention 是 vLLM 最有代表性的核心机制。传统 LLM 推理系统通常为每个请求分配连续 KV Cache 显存，但请求长度不同、生成长度动态变化，容易造成显存碎片和浪费。PagedAttention 借鉴操作系统虚拟内存分页思想，将 KV Cache 切分为固定大小的 block，使逻辑上的连续序列可以映射到物理上不连续的 cache block。

其思想可以类比为：

```text
传统方式：
Request A KV Cache -> 连续显存区域
Request B KV Cache -> 连续显存区域

PagedAttention：
Request A logical blocks -> physical block 1, 5, 9
Request B logical blocks -> physical block 2, 3, 8
```

这样做的好处是：

1. 降低显存碎片；
2. 提高 batch size；
3. 支持不同请求之间共享 prefix KV Cache；
4. 更适合长上下文和动态生成长度场景。

vLLM 当前的 paged attention kernel 与 paged KV cache 兼容，其中 key cache 和 value cache 会被存储在不同 block 中。官方文档也提醒，Paged Attention 设计文档是基于原始论文的历史文档，但其中关于 paged KV cache block 的高层思想仍有助于理解 vLLM。

------

## 6.2 Continuous Batching

Continuous Batching 是 vLLM 提升吞吐量的重要机制。

普通 batching 通常要求一批请求同时开始、同时执行。如果某些请求很短，另一些请求很长，短请求完成后 GPU 资源不能立即被新请求充分利用。而 continuous batching 允许系统在每一轮 decode/prefill 迭代中动态加入新请求、移除已完成请求，从而保持 GPU 利用率。

可以简单理解为：

```text
传统 batching：
Batch 固定 → 等整批请求处理完 → 再处理下一批

Continuous batching：
每一轮调度都动态更新 batch
完成的请求退出，新请求加入
```

------

## 6.3 Scheduler

Scheduler 是 vLLM 的调度核心，它决定每一轮执行哪些请求、每个请求执行多少 token，以及如何在 prefill 和 decode 之间分配资源。

vLLM V1 的统一调度器将 prompt tokens 和 output tokens 统一处理，通过 `{request_id: num_tokens}` 这类结构为请求动态分配固定 token budget。这种设计降低了 prefill 和 decode 之间的强耦合，使 chunked prefill、prefix caching 和 speculative decoding 更容易整合进统一调度框架。

Scheduler 的基本职责可以概括为：

```text
输入：
- 等待队列中的请求
- 正在运行的请求
- 每个请求的 token 状态
- 当前 KV Cache 可用空间
- GPU 执行资源

输出：
- 本轮执行哪些请求
- 每个请求执行多少 token
- 是否需要分配新的 KV Cache block
```

Scheduler 是 vLLM 性能的核心路径之一。调度策略会直接影响 TTFT、吞吐量、请求排队时间和 GPU 利用率。

------

## 6.4 KV Cache Manager

KV Cache Manager 负责管理推理过程中所有请求的 KV Cache。它不是简单地为每个请求分配一整块显存，而是维护一个 block pool。

vLLM V1 的 prefix caching 实现在 KV Cache Manager 中，核心数据结构是 `KVCacheBlock`，其中包含 block ID、block hash、ref count 等信息。系统初始化时会预先分配所有 KVCacheBlock 形成 block pool，并通过 free block queue、cache blocks 映射和 request blocks 映射管理 block。

KV Cache Manager 可以抽象为：

```text
KV Cache Manager
├── Block Pool
│   ├── KVCacheBlock 0
│   ├── KVCacheBlock 1
│   ├── KVCacheBlock 2
│   └── ...
│
├── Free Block Queue
│
├── Cache Blocks
│   └── block_hash -> block_id
│
└── Request Blocks
    └── request_id -> block_ids
```

其主要操作包括：

1. 查询已有 prefix 是否命中；
2. 为新 token 分配 block；
3. 增加或减少 block 引用计数；
4. 请求结束后释放 block；
5. 在空间不足时执行驱逐。

Scheduler 会调用 `kv_cache_manager.get_computed_blocks()` 获取已经计算过的 blocks，然后调用 `allocate_slots()` 分配新 blocks。

------

## 6.5 Automatic Prefix Caching

Automatic Prefix Caching，简称 APC，用于复用相同前缀的 KV Cache。官方文档说明，APC 会缓存已有请求的 KV Cache，如果新请求和之前请求共享相同前缀，就可以直接复用对应 KV Cache，从而跳过共享部分的重复计算。

适合 APC 的典型场景包括：

1. 多个用户反复查询同一篇长文档；
2. 多轮对话中，后续请求共享前面聊天历史；
3. Agent 系统中多个工具调用共享相同 system prompt；
4. RAG 场景中多个问题共享相同 retrieved context。

APC 对 prefill 阶段收益明显，但不会减少 decode 阶段生成新 token 的计算。官方文档也指出，当请求不共享 prefix，或者主要时间消耗在长答案生成时，APC 的收益会降低。

------

## 6.6 分布式并行机制

vLLM 支持多种并行方式：

| 并行方式             | 作用                               |
| -------------------- | ---------------------------------- |
| Tensor Parallelism   | 将模型层内部矩阵计算切分到多张 GPU |
| Pipeline Parallelism | 将模型不同层切分到不同 GPU 或节点  |
| Data Parallelism     | 多个副本并行处理不同请求           |
| Expert Parallelism   | MoE 模型中将专家分布到不同设备     |
| Context Parallelism  | 面向长上下文的上下文维度并行       |

 vLLM 支持 tensor、pipeline、data、expert 和 context parallelism。

部署策略上，官方建议：

- 模型能放入单卡：不需要分布式；
- 模型不能放入单卡但能放入单节点多卡：使用 tensor parallel；
- 模型不能放入单节点：组合 tensor parallel 和 pipeline parallel。

------

# 7. 质量属性分析

## 7.1 性能

vLLM 的性能优化主要来自以下方面：

- PagedAttention；
- continuous batching；
- chunked prefill；
- prefix caching；
- CUDA/HIP graph；
- optimized attention kernels；
- optimized MoE/GEMM kernels；
- speculative decoding；
- torch.compile。

从架构角度看，vLLM 的性能不是靠单点优化，而是靠调度、缓存、内存管理、GPU 执行和分布式并行的整体协同。

------

## 7.2 显存效率

vLLM 通过 PagedAttention 和 KV Cache Manager 提高显存效率。PagedAttention 将 KV Cache 拆分成 block，减少连续显存分配带来的碎片问题。Prefix caching 则让相同 prefix 的请求共享已有 KV Cache，减少重复 prefill 计算。

这类设计非常适合长上下文、多轮对话和共享 system prompt 的在线服务场景。

------

## 7.3 可扩展性

vLLM 的可扩展性体现在两个方面。

第一是模型规模扩展。通过 tensor parallel 和 pipeline parallel，可以将大模型切分到多张 GPU 或多个节点上。

第二是请求吞吐扩展。通过 data parallel、多个 API Server、多个 Engine Core 和多个 GPU Worker，可以同时处理更多请求。官方架构文档说明，当使用 data parallelism 时，API Server 数量默认会扩展到 data parallel size，每个 API Server 可以通过 many-to-many topology 连接到所有 Engine Core。

------

## 7.4 可维护性

vLLM 的模块边界较清晰：

- API Server 负责服务接口；
- Engine Core 负责调度和 KV Cache；
- GPU Worker 负责模型执行；
- Attention backend 负责底层算子；
- Metrics 负责监控输出。

这种结构有利于工程维护。但另一方面，vLLM 涉及 CUDA kernel、分布式通信、调度策略、模型适配和多硬件后端，整体复杂度较高，二次开发门槛并不低。

------

## 7.5 可观测性

vLLM 提供日志指标和 Prometheus 指标。官方 metrics 文档说明，LoggingStatLogger 每 5 秒输出 running/waiting requests、GPU cache usage、prompt tokens/s、generation tokens/s 和 prefix cache hit rate 等关键指标；PrometheusStatLogger 则通过 `/metrics` endpoint 暴露 Prometheus-compatible 指标。

常见监控指标包括：

| 指标                  | 说明                 |
| --------------------- | -------------------- |
| running requests      | 当前正在执行的请求数 |
| waiting requests      | 当前等待调度的请求数 |
| GPU cache usage       | GPU KV cache 使用率  |
| prompt tokens/s       | prefill 吞吐         |
| generation tokens/s   | decode 吞吐          |
| TTFT                  | 首 token 延迟        |
| TPOT                  | 每输出 token 时间    |
| prefix cache hit rate | prefix cache 命中率  |

这些指标能够帮助运维人员判断系统瓶颈是在排队、prefill、decode、KV Cache 还是 GPU 执行。

------

## 7.6 可移植性

vLLM 不只支持 NVIDIA GPU，也支持 AMD GPU、CPU，以及 Google TPU、Intel Gaudi、Huawei Ascend、Apple Silicon 等硬件插件。官方 README 明确列出了这些硬件支持范围。

这说明 vLLM 的体系结构在底层执行层做了一定抽象，使其能够适配不同硬件后端。不过，硬件后端越多，测试和维护成本也会越高。

------

# 8. 架构优点与不足

## 8.1 架构优点

### 8.1.1 抓住了 LLM Serving 的核心瓶颈

vLLM 的架构设计没有停留在普通 API 封装层，而是深入到 LLM serving 的核心瓶颈：KV Cache、batching、调度和显存管理。PagedAttention 论文明确指出，KV Cache 巨大且动态变化是 LLM serving 的关键问题，而 vLLM 正是围绕这一点构建系统。

### 8.1.2 模块分工清晰

API Server、Engine Core、Scheduler、KV Cache Manager、GPU Worker 的职责划分较清晰。这种设计方便独立优化各个模块。

### 8.1.3 性能导向明确

vLLM 的主要设计都服务于性能目标，包括 continuous batching、PagedAttention、prefix caching、chunked prefill、optimized kernels 和 speculative decoding。

### 8.1.4 适合生产部署

vLLM 提供 OpenAI-compatible API、streaming outputs、Prometheus metrics、多 GPU/多节点部署能力，能够比较方便地接入现有 LLM 应用系统。

### 8.1.5 扩展能力强

vLLM 支持大量模型结构、多种量化方式、多种并行方式和多硬件后端，因此适合构建通用 LLM 推理平台。

------

## 8.2 架构不足与风险

### 8.2.1 系统复杂度高

vLLM 同时涉及模型执行、异步服务、调度、KV Cache、CUDA kernel、分布式并行、量化和多模态支持。对于初学者而言，理解和修改成本较高。

### 8.2.2 多进程通信带来额外开销

API Server、Engine Core 和 GPU Worker 之间需要跨进程通信。虽然这种设计带来了隔离性和并发能力，但也会引入 IPC/ZMQ 通信开销和进程管理复杂度。官方架构文档说明，API Server 与 Engine Core 通过 ZMQ sockets 通信。

### 8.2.3 对 CPU 和网络资源敏感

Engine Core 需要持续调度请求，GPU Worker 需要不断执行模型 forward。在多节点部署中，还需要保证节点环境一致和高速网络通信。官方文档也建议多节点部署时保持相同执行环境，并推荐使用容器镜像。

### 8.2.4 性能问题定位较困难

由于性能受到请求长度、batching、prefix cache、KV Cache、GPU kernel、并行通信和模型结构共同影响，当系统延迟变高或吞吐下降时，排查难度较大。

### 8.2.5 高性能优化增加维护成本

vLLM 为了性能支持多种 attention kernel、MoE kernel、CUDA/HIP graph、torch.compile 和不同量化方式。这些能力虽然提升了性能，但也增加了兼容性测试和回归维护成本。

------

# 9. 总结

vLLM 是一个面向大语言模型推理服务的高性能软件系统。它的体系结构围绕 LLM serving 的核心问题展开：如何高效管理 KV Cache，如何提高 GPU 利用率，如何处理大量并发请求，如何支持多 GPU 和多节点部署。

从架构上看，vLLM 采用了分层架构、客户端-服务器架构、异步事件驱动架构、主从协同架构和分布式架构的组合。其核心结构可以概括为：

```text
API Server
    ↓
Engine Core
    ↓
Scheduler + KV Cache Manager
    ↓
GPU Worker
    ↓
Model Execution / Attention Kernel
```

其中，PagedAttention、Continuous Batching、Scheduler 和 KV Cache Manager 是 vLLM 最关键的设计机制。PagedAttention 解决 KV Cache 显存浪费问题，Continuous Batching 提高 GPU 利用率，Scheduler 负责请求级资源分配，KV Cache Manager 负责 block 级显存管理和 prefix cache 复用。

总体来看，vLLM 的优点是性能导向明确、模块划分较清晰、生产部署能力强、扩展性好；不足是系统复杂度高、调试和二次开发门槛较高、多进程和分布式部署对 CPU/网络/环境一致性要求较高。