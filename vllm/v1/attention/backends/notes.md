# vLLM V1 Attention Backends 架构深度解析笔记（聚焦 CPU / NVIDIA GPU / AMD GPU）

> 本文档面向深入学习 vLLM V1 核心架构与算子后端调度机制，重点梳理 **CPU**、**NVIDIA GPU (CUDA)** 与 **AMD GPU (ROCm)** 三大主流计算后端的设计原理、核心抽象接口、全生命周期调用链，以及本目录下各文件的职责定位。

---

## 一、核心认知：Attention“数学机制” vs “算子后端”

在阅读本目录代码前，最重要的一步是区分**模型层的数学机制（Mechanism）**与**系统层的执行后端（Backend）**：

### 1. 训练阶段固定的是什么？——【数学机制 / 模型架构】
模型在预训练/微调阶段（固化在 HuggingFace `config.json` 和权重张量中）就已经决定了它采用哪种**注意力数学公式与状态形态**：
- **标准多头/分组查询注意力（MHA / GQA / MQA）**：如 Llama-3、Qwen-2.5/3（决定 `num_heads`, `num_kv_heads`, `head_size`）。
- **局部修饰变体**：是否带滑动窗口（Sliding Window，如 Gemma / Mistral）、Attention Sinks（如 GPT-OSS）、ALiBi 位置偏置、Logits Softcap、多模态双向前缀掩码（`mm_prefix`）。
- **多头潜在注意力（MLA, Multi-head Latent Attention）**：如 DeepSeek-V2 / V3 / R1，将 KV 压缩到低秩潜在向量 `(kv_c, k_pe)`（例如 `512 + 64 = 576` 维）以大幅压缩 KV Cache。
- **稀疏注意力（Sparse Attention） / 线性注意力（Mamba / GDN / ShortConv）**：由模型结构本身决定。

> **结论 1**：推理引擎**不能**擅自把 GQA 模型改成 MLA，也不能去掉滑动窗口——否则数学上不等价，输出会完全错误。

### 2. 推理阶段动态选择的是什么？——【硬件执行后端（Attention Backend）】
对于**同一种数学机制**（例如同样算 GQA + Paged KV Cache，或者同样算 MLA），在不同硬件架构、不同 Batch 形态、不同量化精度下，**最高效的底层并行算法、寄存器/共享内存分块（Tiling）和硬件指令集完全不同**！

vLLM 在推理启动加载模型时，会根据 **【模型机制特征 + 运行时配置（量化/并行/块大小） + 当前硬件算力】** 动态选择最匹配的 `AttentionBackend`：
- 同样跑 **Qwen / Llama（标准 GQA）**：
  - **NVIDIA Hopper (H100/H800, SM90)** $\rightarrow$ 自动选 `FLASH_ATTN`（底层调异步 WGMMA + TMA 的 **FlashAttention-3**）。
  - **NVIDIA Blackwell (B200/GB200, SM100)** $\rightarrow$ 自动选 `FLASHINFER`（底层调第五代 Tensor Core 的 **TensorRT-LLM `trtllm-gen`** 内核）。
  - **AMD Instinct (MI300X/MI350, CDNA3/4)** $\rightarrow$ 自动选 `ROCM_ATTN`（HIP PagedAttention + Triton Prefill）或 `ROCM_AITER_FA` / `ROCM_AITER_UNIFIED_ATTN`。
  - **x86 / ARM CPU** $\rightarrow$ 自动选 `CPU_ATTN`（底层进一步自动探测 Intel **AMX** / **AVX-512** / ARM **NEON** C++ 算子）。
- 同样跑 **DeepSeek-V3 / R1（MLA）**：
  - **NVIDIA SM100** $\rightarrow$ `FLASHINFER_MLA`；**SM90** $\rightarrow$ `FLASH_ATTN_MLA` / `FLASHMLA`；**AMD ROCm** $\rightarrow$ `ROCM_AITER_MLA`；**Intel Xeon (支持 AMX)** $\rightarrow$ `AMX_MLA`；**普通 CPU** $\rightarrow$ `CPU_MLA`。

### 3. Attention 后端都是“通用”的吗？
**“上层抽象协议统一，但底层实现既不跨硬件通用，也不跨所有特性通用。”**
1. **对上层引擎统一**：所有后端都实现相同的四件套接口（`AttentionBackend` / `AttentionMetadata` / `AttentionMetadataBuilder` / `AttentionImpl`），因此 `EngineCore` 的调度器（Scheduler）和分页块管理器（KVCacheManager）几乎不需要关心底层跑的是哪家显卡或 CPU。
2. **硬件绑定度分层**：
   - **强硬件专有后端**：`FLASH_ATTN` (FA3/FA4)、`FLASHINFER`、`FLASHMLA`、`CUTLASS_MLA` 强绑定 NVIDIA GPU 甚至特定 SM 代际；`ROCM_ATTN`、`ROCM_AITER_*` 强绑定 AMD HIP/CDNA；`CPU_ATTN`、`AMX_MLA` 强绑定 CPU 指令集。
   - **跨 GPU 较通用后端**：`TRITON_ATTN` 和 `TRITON_MLA` 用 OpenAI Triton 编写，能同时运行在 NVIDIA CUDA 和 AMD ROCm（甚至 Intel XPU）上，常作为新硬件或特殊超参的**通用高性能兜底（Fallback）**；`FLEX_ATTENTION` 基于 PyTorch `torch.compile` + `flex_attention`。
3. **能力矩阵（Capability Matrix）校验与自动降级**：
   每个后端在 `AttentionBackend.validate_configuration()` 中严格声明自己支持的 `head_size`、`dtype`、`kv_cache_dtype`（如 FP8 / NVFP4）、`block_size`、是否支持 `sink` / `sliding_window` / `dcp` 等。若第一顺位后端不支持当前模型的某项特性，平台选择器会**自动顺位降级**到下一个通过校验的候选后端。
   甚至在**同一个混合模型（Hybrid Model）**中，不同层组（如全注意力层 vs 滑动窗口层 vs Mamba 线性层）在同一次推理里可以同时绑定**不同的 Attention Backend**！

---

## 二、核心概念与“四件套”接口设计（`vllm/v1/attention/backend.py`）

vLLM V1 将每个 Attention 后端拆解为职责正交的四个核心类：

| 核心组件 | 基类位置 | 生命周期与实例数量 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **1. 后端描述符** | `AttentionBackend` | 静态类（不实例化） | 声明能力边界（支持的 dtype / head_size / block_size / KV Layout）、执行 `validate_configuration()` 准入校验，充当工厂返回 `Impl` 类和 `Builder` 类。 |
| **2. 算子执行器** | `AttentionImpl` / `MLAAttentionImpl` | 模型加载时**每层 1 个实例** (`layer.impl`) | 持有层超参（head 数、scale、sliding_window、量化 scale 等）；提供 `do_kv_cache_update()`（写分页缓存）和 `forward()`（或 MLA 的 `forward_mha` + `forward_mqa`）调用底层 C++/CUDA/HIP/Triton 核函数。 |
| **3. 元数据构建器** | `AttentionMetadataBuilder` | Worker 初始化 KV Cache 时**每个 `AttentionGroup` 1 个实例** | 预分配持久化 GPU/Pinned-CPU 缓冲区（供 CUDA Graph 捕获固定内存地址）；每个推理 Step 调用 `build(common_prefix_len, common_attn_metadata)` 生成后端专属 Metadata。 |
| **4. 步级元数据包** | `AttentionMetadata` | **每个推理 Step、每个 `AttentionGroup` 生成 1 份** | 封装当前 Batch 供底层 Kernel 直接读取的张量句柄（如 `query_start_loc`、`seq_lens`、`block_table`、分块调度表 `scheduler_metadata`、FlashInfer wrapper 等），同组内所有层共享同一份对象！ |

### 理解 V1 引擎必须掌握的 5 个关键概念

1. **Unified Ragged Batch（统一变长输入，消除 Prefill/Decode 阶段硬隔离）**
   - 在 vLLM V0 中，每次迭代要么全是 Prefill，要么全是单 token Decode。
   - 在 **vLLM V1** 中，调度器原生基于 **Chunked Prefill（分块预填充）** 工作：同一个 Batch 里既有正在生成的 Decode 请求（`query_len = 1`），也有刚进来或正在续算的 Prefill/Extend 请求（`query_len > 1`）。所有请求的输入 token 被拍平拼接成二维张量 `[num_actual_tokens, num_heads, head_size]`，通过 `CommonAttentionMetadata` 中的前缀和数组 `query_start_loc`（即 `cu_seqlens_q`，长度 `batch_size + 1`）和总上下文长度 `seq_lens`（长度 `batch_size`）界定每个请求的边界。

2. **两种后端执行流派：Unified Kernel 流派 vs Split-Batch (Decode + Prefill) 流派**
   - **Unified 流派**（代表：`FLASH_ATTN` FA2/FA3、`TRITON_ATTN`、`ROCM_AITER_UNIFIED_ATTN`、`CPU_ATTN`）：
     `reorder_batch_threshold = None`。不需要拆分 Batch，直接把整个混合 Batch 喂给一个支持 `page_table` + `cu_seqlens_q` 的统一核函数一次性算完！
   - **Split-Batch 流派**（代表：`FLASHINFER`、`ROCM_AITER_FA`、所有 **MLA 后端**）：
     因为 Decode（访存受限，适合 MQA / Split-KV / XQA / ASM 专用核）与 Prefill（计算受限，适合 Tensor Core 大分块 FMHA）最优算子形态差异巨大，它们的 `MetadataBuilder` 会设置 `reorder_batch_threshold = 1`（或投机步长）。`ModelRunner` 在每步构建元数据前调用 `utils.py:reorder_batch_to_split_decodes_and_prefills()`，把 `InputBatch` 原地重排为：
     `[ Decode 请求 | Short Extend | Long Extend | Pure Prefill ]`
     这样 `impl.forward()` 只需零拷贝切片 `query[:num_decode_tokens]` 和 `query[num_decode_tokens:]`，即可分别调用极速 Decode 内核与 Prefill 内核！

3. **KV Cache 物理布局协商（`KVCacheLayout`）**
   - 不同硬件内核对单个 Block 内部维度顺序要求不同：
     - `LBNHC`（对应 `NHD`：`[num_blocks, block_size, num_kv_heads, 2*head_size]`）：`FLASH_ATTN` 等默认偏好。
     - `LBHNC`（对应 `HND`：`[num_blocks, num_kv_heads, block_size, 2*head_size]`）：`CPU_ATTN`、Blackwell `FLASHINFER` (`trtllm-gen`)、`ROCM_AITER_UNIFIED_ATTN` 偏好。
     - `LHBNC`（K 与 V 拆成两个外层大平面）：`ROCM_ATTN` 原生 HIP 内核要求。
   - `EngineCore` 启动时通过 `utils.py:resolve_kv_cache_layout()` 收集所有层后端支持的布局求交集，决议出全局统一布局。

4. **不透明自定义算子（Opaque Custom Op）与 `ForwardContext` 穿透 `torch.compile`**
   - PyTorch Dynamo/Inductor 擅长融合逐元素算子（如 RMSNorm、SiLU、Quant），但无法追踪复杂的 C++/CUDA/HIP PagedAttention，且 `attn_metadata` 是复杂 Python 对象不能作为图张量入参。
   - 因此在 CUDA / ROCm / CPU 上，`Attention.forward()` 并不直接调 `self.impl.forward()`，而是调用注册好的 PyTorch 自定义算子：
     1. `torch.ops.vllm.unified_kv_cache_update(key, value, layer_name)` $\rightarrow$ 内部通过全局线程局部上下文 `get_forward_context()` 拿到 `slot_mapping` 和 `layer.kv_cache`，调用 `layer.impl.do_kv_cache_update()`。
     2. `torch.ops.vllm.unified_attention_with_output(query, key, value, output, layer_name, kv_cache_dummy_dep)` $\rightarrow$ 从 `get_forward_context()` 拿到当前步构建好的 `attn_metadata[layer_name]`，调用 `layer.impl.forward()`。
   - 这样对 `torch.compile` 而言，整层 Attention 只是一个干净的黑盒节点（Piecewise CUDA Graph 也正是在这个节点处切分前后静态图！）。

5. **CUDA Graph 支持等级（`AttentionCGSupport`）**
   - 定义在 `backend.py`：`ALWAYS (3)` > `UNIFORM_BATCH (2)` > `UNIFORM_SINGLE_TOKEN_DECODE (1)` > `NEVER (0)`。
   - Worker 启动时取全模型所有 `AttentionGroup` 的最低等级，决定开启 **Full CUDA Graph**（连 Attention 算子一起录进整张 CUDA 图，CPU 启动开销极低，如 FA3 / Triton）还是 **Piecewise CUDA Graph**（分段图，Attention 保持 Eager 执行）。

---

## 三、本目录（`vllm/v1/attention/backends/`）全景地图与重点后端详解

下面按硬件与职责对本目录下的文件进行归类，重点剖析与你相关的 **CPU、NVIDIA GPU、AMD GPU** 后端（特定模型的定制稀疏后端与其他小众硬件后端仅列出一句话定位，阅读源码时可直接略过）。

### 1. 公共基础设施（必读）
- `registry.py`：定义 `AttentionBackendEnum`、`MambaAttentionBackendEnum` 与 `@register_backend` 插件覆盖机制（保存类路径字符串以支持懒加载）。
- `utils.py`：核心工具集，包括全局 KV Cache 布局决议（`resolve_kv_cache_layout`）、混合 Batch 四段重排（`reorder_batch_to_split_decodes_and_prefills`）、Prefill/Decode 分界计算（`split_decodes_and_prefills`）等。
- `fa_utils.py`：FlashAttention 版本探测（FA2 / FA3 / FA4）及底层绑定辅助函数。
- `composite.py`：复合后端路由框架，可将两个后端动态组合（例如多模态模型图像双向 Prefill 走 Triton、纯文本因果 Decode 走 FlashInfer/FA，派生出 `triton_flash_attn.py` 和 `triton_flashinfer.py`）。

---

### 2. CPU 后端阵营（x86 AVX2/AVX512/AMX & ARM NEON & RISC-V）
CPU 没有 CUDA Graph，核心瓶颈在于**多核 OpenMP 负载均衡、Cache 局部性与 SIMD/矩阵单元利用率**：
- **`cpu_attn.py` (`CPU_ATTN` — CPU 标准注意力主力后端)**：
  - **支持范围**：所有标准 MHA/GQA/MQA、Encoder-Only、Cross-Attention 模型，支持 FP32/BF16/FP16 激活与 FP8 KV Cache，要求 `block_size` 为 32 的倍数（默认 128），固定采用 head-major 的 `LBHNC` 布局。
  - **ISA 动态分派（`_get_attn_isa`）**：在 Builder 初始化时自动探测主机 CPU 指令集，将标签（`"amx"` / `"vec"` / `"vec16"` / `"neon"` / `"rvv"`）写入 `layer.isa`。
  - **两步算子调用**：
    1. `do_kv_cache_update` $\rightarrow$ `ops.cpu_attn_reshape_and_cache`：在写入 KV Cache 的同时完成针对 AMX/VNNI 友好的内存重排。
    2. `build` 阶段调用 `ops.cpu_attn_get_scheduler_metadata` 预生成多核 Split-KV 调度表；`forward` 阶段调用 `ops.cpu_attention_with_kv_cache`（位于 `csrc/cpu/`）统一完成 Prefill 与 Decode。
- **`mla/amx_mla.py` (`AMX_MLA` — Intel AMX 高性能 CPU MLA 后端)**：
  - 当 x86 CPU 支持 **Intel AMX Tile 指令集**（如第 4/5 代至强 Sapphire/Emerald Rapids 及更新）且跑 BF16 MLA 模型（如 DeepSeek-V3/R1）时，`CpuPlatform` **优先自动选择它**。
  - 权重加载后将 `W_UK` / `W_UV` 预打包为 VNNI 格式；`forward_mha` 直接在 576 维潜在空间调用 `ops.cpu_mla_extend`（支持 Chunked Prefill 和 Prefix Caching）；`forward_mqa` 调用 `ops.cpu_mla_decode` 多核分块并行规约。
- **`mla/cpu_mla.py` (`CPU_MLA` — 通用 CPU MLA 参考后端)**：
  - 当 CPU **不支持 AMX**（如普通 AVX2/AVX512 PC 或 ARM CPU）跑 MLA 模型时的功能兜底后端。限制 `block_size=16`，禁用 Chunked Prefill，Prefill 走 `mla/prefill/cpu_sdpa.py`（PyTorch 原生 SDPA），Decode 走 `ops.mla_decode_kvcache_cpu`。

---

### 3. NVIDIA GPU (CUDA) 后端阵营
NVIDIA 平台根据 GPU 架构代际（Ampere `SM80` / Ada `SM89` / Hopper `SM90` / Blackwell `SM100` & `SM120`）精细化路由：

#### (A) 标准 MHA / GQA 模型后端
- **`flash_attn.py` (`FLASH_ATTN` — Ampere / Ada / Hopper 默认首选)**：
  - 自动选择内核代数：SM80/89 用 **FA2**；SM90 (H100/H800) 用 **FA3**（支持 `AttentionCGSupport.ALWAYS` 全图捕获、AOT `scheduler_metadata`、FP8 KV Cache、Attention Sinks）；特定配置（如 Blackwell `head_size=256` 或 `mm_prefix`）启用基于 CuTe DSL JIT 的 **FA4**。
  - 采用 Unified Varlen 模式，单次 `flash_attn_varlen_func` 同时算完混合 Prefill + Decode，并支持共享长系统提示词的 **Cascade Attention**。
- **`flashinfer.py` (`FLASHINFER` — Blackwell SM100 默认首选 & NVFP4 主力)**：
  - 采用 **Split-Batch + Plan-Run** 架构：每步先在 `build()` 中拆分 Decode 与 Prefill 并执行 `plan()`，再在 `forward()` 中分别调用最优内核。
  - 在 **Blackwell SM100 (B200/GB200)** 上，自动路由到集成在 FlashInfer 中的 **TensorRT-LLM `trtllm-gen` 内核**（`trtllm_batch_context_with_kv_cache` + `trtllm_batch_decode_with_kv_cache`），原生支持 `nvfp4` KV Cache 和注意力输出 FP8/FP4 融合量化；在其他场景支持 NVIDIA **XQA** Decode 内核或 FlashInfer 原生 Paged Wrapper。

#### (B) MLA（DeepSeek-V2/V3/R1）模型后端
所有 GPU MLA 后端均继承自 `vllm/model_executor/layers/attention/mla_attention.py` 中的 `MLACommonBackend` / `MLACommonImpl`：
- **Prefill (`forward_mha`) 统一插件化**：由 `mla/prefill/selector.py:get_mla_prefill_backend()` 独立选择上投影展开后的 MHA 内核（SM90 选 `FLASH_ATTN` FA3；SM100 选 `FLASH_ATTN` FA4 或 `TRTLLM_RAGGED` 或 `FLASHINFER`）。
- **Decode (`forward_mqa`) 各显神通**：
  - `mla/flashinfer_mla.py` (`FLASHINFER_MLA`)：**Blackwell SM100 第一优先级**，调用 `trtllm_batch_decode_with_kv_cache_mla`（或 `cute-dsl`）。
  - `mla/flashattn_mla.py` (`FLASH_ATTN_MLA`)：**Hopper SM90 第一优先级**，利用 FA3 算权重吸收后的 MQA，且可将长度 $\le 512$ 的短 Prefill 并入 Decode 路径加速。
  - `mla/flashmla.py` (`FLASHMLA`)：DeepSeek 官方开源的 Hopper 高性能 MLA Decode 内核封装（SM90 第二顺位）。
  - `mla/cutlass_mla.py` (`CUTLASS_MLA`)：基于 NVIDIA CUTLASS 编写的 Blackwell SM100 MLA 内核。

---

### 4. AMD GPU (ROCm) 后端阵营
AMD GPU 分为数据中心 **CDNA 系列**（MI250 `gfx90a`、MI300X/MI325X `gfx942`、MI350 `gfx950`）和消费级 **RDNA 系列**（`gfx11xx` / `gfx12xx`），核心围绕 **HIP 原生算子** 与 **AMD AITER (AI Tensor Engine for ROCm)** 算子库构建：
- **`rocm_attn.py` (`ROCM_ATTN` — ROCm 传统默认后端)**：
  - **混合执行**：Decode 阶段在满足条件（`block_size` 为 16/32，`head_size` 为 64/128，无滑动窗口/Sink）时调用 `csrc/rocm/attention.cu` 中的 **手写 HIP C++ PagedAttention 内核**；Prefill 阶段或超参越界时自动切回 **Triton Context/Paged 内核**（见 `ops/chunked_prefill_paged_decode.py`）。
  - 注意：其原生 HIP 内核要求 K/V 外层分离的 `LHBNC` 布局，因此不支持跨节点 KV Connector 传输。
- **`rocm_aiter_fa.py` (`ROCM_AITER_FA` — CDNA3/4 MI300X/MI350 高吞吐后端)**：
  - 将混合 Batch 严格切分为 **`[Decode | Extend | Pure Prefill]`** 三段：
    - Pure Prefill 调用 `rocm_aiter_ops.flash_attn_varlen_func`；
    - Extend（带缓存的 Chunked Prefill）gather 历史 KV 或分段计算后用 `merge_attn_states` 合并；
    - Decode 调用 **AITER Gluon Triton Paged Decode**（配合 Shuffle KV 布局支持 128 大块）或 **AITER 手写汇编 `pa_fwd_asm`**。
- **`rocm_aiter_unified_attn.py` (`ROCM_AITER_UNIFIED_ATTN` — AITER 统一内核后端)**：
  - 调用 `aiter.ops.triton.unified_attention`，采用标准块紧凑 `LBHNC` 布局（完美支持 PD 分离 KV Connector），单个 Unified Kernel 同时处理 Prefill 与 Decode，也是 RDNA 架构开启 AITER 时的首选。
- **AMD MLA 后端**：
  - `mla/rocm_aiter_mla.py` (`ROCM_AITER_MLA`)：AMD GPU 上运行 DeepSeek MLA 的首选后端，Decode 调用 AITER 持久化 ASM 内核或 `mla_gluon`，Prefill 配合 `mla/prefill/aiter_flash_attn.py`。
  - `mla/aiter_triton_mla.py` (`ROCM_AITER_TRITON_MLA`)：基于 AITER Triton 的 MLA 备选后端。

---

### 5. 跨 GPU 通用后端（NVIDIA CUDA + AMD ROCm 共享）
- **`triton_attn.py` (`TRITON_ATTN`)**：
  - 纯 OpenAI Triton 实现的 Unified Paged Attention（底层调用 `ops/triton_unified_attention.py`），在 NVIDIA 和 AMD GPU 上都能直接运行，且支持 **全套高级特性**（滑动窗口、Sink、ALiBi、`mm_prefix`、Per-token-head INT4/INT8/FP8 量化、全图 CUDA Graph `ALWAYS`）。
  - 内置巧妙的 **2D / 3D Grid 自适应切换**：Batch 较大时跑 2D Grid `(num_q_blocks, num_kv_heads)`；并发请求较少（`< seq_threshold_3D`）时自动切换为沿 KV 长度切 16 段的 **3D Split-KV 分段 Softmax 内核**，防止小 Batch 下 GPU 大量计算单元闲置。
- **`mla/triton_mla.py` (`TRITON_MLA`)**：纯 Triton 实现的跨平台 MLA 后端（也是 NVIDIA RTX 50 系 `SM120` 当前默认首选 MLA 后端）。
- **`flex_attention.py` (`FLEX_ATTENTION`)**：基于 PyTorch 2.5+ `torch.nn.attention.flex_attention` 编译生成的通用后端，便于快速定制特殊 Score/Mask 修改器。

---

### 6. 其他可略过文件速查（供排查目录时参考）
- **状态空间 / 线性注意力伪后端**（复用 Attention 元数据管线管理循环状态）：`mamba_attn.py`, `mamba1_attn.py`, `mamba2_attn.py`, `linear_attn.py`, `gdn_attn.py` (Qwen3-Next Gated DeltaNet), `short_conv_attn.py`, `recoverssm_metadata.py`。
- **特定模型 / 极端量化 / 其他硬件特化后端**：
  - `*_diffkv.py`：K 和 V 维度不等（DiffKV）的特化后端；
  - `turboquant_attn.py`：TurboQuant 极限压缩 KV 专用后端；
  - `hpc_attn.py` / `b12x.py` / `mla/tokenspeed_mla.py`：针对特定卡型与特定模型尺寸的特化算子；
  - `mla/*_sparse*.py` / `mla/indexer.py`：DeepSeek V3.2 / V4 等稀疏 Top-K MLA 专用后端；
  - `mla/xpu_mla_sparse.py`：Intel XPU 专用后端。

---

## 四、全生命周期调用链：从 vLLM Core 初始化到每步算子执行

### 阶段 1：模型加载期 —— 逐层动态选后端并实例化 `Impl`
发生在每个 Worker 进程的 `load_model()` 期间：

```text
Worker.load_model()
 └── 构建模型各层 TransformerBlock
      └── Attention.__init__()  [vllm/model_executor/layers/attention/attention.py]
          (或 MLAAttention.__init__() [vllm/model_executor/layers/attention/mla_attention.py])
           ├── 1. selector.get_attn_backend(...)  [vllm/v1/attention/selector.py]
           │      ├── 组装 AttentionSelectorConfig (汇总 head_size, dtype, kv_cache_dtype, use_mla, sink, swa 等)
           │      └── current_platform.get_attn_backend_cls(...)
           │            ├── NVIDIA : CudaPlatformBase.get_attn_backend_cls()  [vllm/platforms/cuda.py]
           │            │             └── 按 _get_backend_priorities() 顺序调用 Backend.validate_configuration()
           │            ├── AMD    : RocmPlatform.get_attn_backend_cls()      [vllm/platforms/rocm.py]
           │            │             └── 按 _get_backend_priorities() 顺序调用 Backend.validate_configuration()
           │            └── CPU    : CpuPlatform.get_attn_backend_cls()       [vllm/platforms/cpu.py]
           │                          └── 标准选 CPU_ATTN；MLA 选 AMX_MLA (有AMX) 或 CPU_MLA (无AMX)
           ├── 2. impl_cls = self.attn_backend.get_impl_cls()
           │      self.impl = impl_cls(...)  # 实例化本层的算子执行器 (如 FlashAttentionImpl)
           └── 3. compilation_config.static_forward_context[layer_name] = self
                  # 将本层注册进全局静态上下文字典，供后续 Custom Op 按层名反查
```

### 阶段 2：EngineCore 启动握手期 —— 收集规格、决议 Layout、分配 KV Cache 与构建 `Builder`
发生在 `EngineCore.__init__` $\rightarrow$ `EngineCore._initialize_kv_caches()`（`vllm/v1/engine/core.py`）：

```text
EngineCore._initialize_kv_caches()  [vllm/v1/engine/core.py]
 ├── 1. model_executor.get_kv_cache_specs()
 │      └── 各 Worker 遍历所有 Attention 层调用 layer.get_kv_cache_spec()
 │          并用 backend.customize_spec(spec) 微调字节打包方式
 ├── 2. resolve_kv_cache_layout()  [vllm/v1/attention/backends/utils.py]
 │      └── 汇总各 Worker 后端的 supported_kv_cache_layouts() 求交集，选定全局唯一物理布局 (如 LBNHC / LBHNC)
 │          并通过 set_kv_cache_layout() 广播给所有 Worker
 ├── 3. model_executor.determine_available_memory()
 │      └── Worker 执行一次 Profile Run（此时 attn_metadata=None，各后端 forward 直接填 0 返回），算出剩余可用显存
 ├── 4. get_kv_cache_configs()
 │      └── 将相同规格的层归并为 KVCacheGroup，计算出可分配的物理块总数 num_gpu_blocks
 └── 5. model_executor.initialize_from_config(kv_cache_configs)
        └── Worker -> GPUModelRunner.initialize_kv_cache()  [vllm/v1/worker/gpu_model_runner.py]
             │        (注: CPUModelRunner 继承自 GPUModelRunner，走完全相同的初始化框架！
             │             Model Runner V2 则对应 vllm/v1/worker/gpu/attn_utils.py:init_attn_backend)
             ├── (a) initialize_attn_backend()
             │        ├── 将同组内相同 (backend, spec, num_heads_q) 的层聚合成 AttentionGroup [vllm/v1/worker/utils.py]
             │        └── _check_and_update_cudagraph_mode(): 查询所有 Builder.get_cudagraph_support() 取木桶最小值
             ├── (b) prepare_kernel_block_sizes(): 对齐管理器逻辑块大小与内核支持的 kernel_block_size
             ├── (c) initialize_metadata_builders()
             │        ├── 调用 group.create_metadata_builders() -> backend.get_builder_cls()(...) 实例化 Builder
             │        └── calculate_reorder_batch_threshold(): 汇总各 Builder 的请求重排阈值
             └── (d) initialize_kv_cache_tensors() / allocate_kv_cache()
                      └── 分配连续大块物理内存/显存，按 KVCacheLayout 切出每层视图绑定到 layer.kv_cache
```

### 阶段 3：每步推理执行期（Step Execution）—— 构建 Metadata 与前向穿透执行
发生在每个推理 Step 的 `EngineCore.step()` $\rightarrow$ `ModelRunner.execute_model(scheduler_output)`：

```text
GPUModelRunner.execute_model(scheduler_output)  (CPUModelRunner 同理)
 ├── 1. _prepare_inputs(scheduler_output)
 │      ├── 若 reorder_batch_threshold 非空:
 │      │    └── reorder_batch_to_split_decodes_and_prefills() 将 InputBatch 原地排成 [Decode | Extend | Prefill]
 │      ├── 构造全模型共享的 CommonAttentionMetadata (query_start_loc, seq_lens, block_table_tensor, slot_mapping 等)
 │      └── 遍历每个 AttentionGroup 调用一次:
 │           └── attn_metadata_i = builder.build(common_prefix_len, common_attn_metadata)
 │               并将产出的 attn_metadata_i 映射到组内所有层: attn_metadata[layer_name] = attn_metadata_i
 │
 └── 2. with set_forward_context(attn_metadata=attn_metadata, vllm_config=..., slot_mapping=...):
         └── self.model(input_ids, positions, ...)
              └── 逐层进入 Attention.forward(query, key, value)  [vllm/model_executor/layers/attention/attention.py]
                   ├── (若 forward_includes_kv_cache_update == False)
                   │    └── torch.ops.vllm.unified_kv_cache_update(key, value, layer_name)
                   │         └── get_attention_context(layer_name) 从 ForwardContext 取出 kv_cache & slot_mapping
                   │         └── layer.impl.do_kv_cache_update(...)  --> 写入分页物理 KV Cache！
                   │
                   └── torch.ops.vllm.unified_attention_with_output(query, key, value, output, layer_name, dummy_dep)
                        └── get_attention_context(layer_name) 从 ForwardContext 取出本层 attn_metadata & kv_cache
                        └── layer.impl.forward(layer, query, key, value, kv_cache, attn_metadata, output)
                             ├── [CPU_ATTN]   -> ops.cpu_attention_with_kv_cache(...)
                             ├── [FLASH_ATTN] -> flash_attn_varlen_func(...)
                             ├── [FLASHINFER] -> trtllm_batch_context/decode 或 wrapper.run(...)
                             ├── [ROCM_ATTN]  -> chunked_prefill_paged_decode(...) (HIP Paged + Triton Prefill)
                             └── [TRITON_ATTN]-> unified_attention(...) (2D / 3D Triton Kernel)
```

---

## 五、推荐阅读源码顺序（配合已生成的就地中文注释）

建议按照以下由顶向下、再由通用到硬件特化的顺序结合代码内注释阅读：
1. **看契约**：`vllm/v1/attention/backend.py`（理解 `AttentionBackend`、`CommonAttentionMetadata`、`AttentionMetadataBuilder`、`AttentionImpl`、`MLAAttentionImpl`）。
2. **看选择**：`vllm/v1/attention/selector.py` $\rightarrow$ `vllm/v1/attention/backends/registry.py` $\rightarrow$ 对比三大平台如何选后端：
   - NVIDIA：`vllm/platforms/cuda.py`（重点看 `_get_backend_priorities` 和 `get_attn_backend_cls`）
   - AMD：`vllm/platforms/rocm.py`（重点看 `_get_backend_priorities`）
   - CPU：`vllm/platforms/cpu.py`（重点看 `get_attn_backend_cls`）
3. **看 Core 编排与调用桥接**：
   - `vllm/v1/engine/core.py`（`_initialize_kv_caches`）
   - `vllm/v1/worker/gpu_model_runner.py`（`initialize_kv_cache` 与 `_build_attn_group_metadata`）及 `vllm/v1/worker/cpu_model_runner.py`
   - `vllm/model_executor/layers/attention/attention.py`（`Attention.__init__`、`Attention.forward`、`unified_attention_with_output`）
4. **看四大经典后端实现范式**：
   - **纯 Triton 跨平台统一范式**（最易读懂算法全貌）：`backends/triton_attn.py`
   - **CPU 多指令集调度范式**：`backends/cpu_attn.py` 与 `backends/mla/amx_mla.py`
   - **NVIDIA 工业级双雄**：Unified 模式的 `backends/flash_attn.py` vs Split-Batch Plan-Run 模式的 `backends/flashinfer.py`
   - **AMD ROCm 双路线**：HIP+Triton 混合的 `backends/rocm_attn.py` vs AITER 三段式的 `backends/rocm_aiter_fa.py` / `backends/rocm_aiter_unified_attn.py`

---

## 六、开发者视角深度对比：`FLASH_ATTN` vs `ROCM_ATTN` vs `TRITON_ATTN` (含 `TRITON_MLA`)

如果你作为底层后端开发者去维护或编写这三个后端，虽然它们对上都继承 `AttentionBackend` 四件套，但在内部面临着 **6 个核心工程维度的迥异权衡**：

| 工程维度 | `FLASH_ATTN` (`flash_attn.py`) | `ROCM_ATTN` (`rocm_attn.py` + `chunked_prefill_paged_decode.py`) | `TRITON_ATTN` (`triton_attn.py`) & `TRITON_MLA` (`triton_mla.py`) |
| :--- | :--- | :--- | :--- |
| **1. KV Cache 物理内存布局契约** | 标准 4D `NHD`: `(B, N, H_kv, D)`。<br/>但因 Hopper/Blackwell 使用硬件 **TMA**，当 `H_kv=1` 时必须调 `canonicalize_singleton_dim_strides` 修复 16B 对齐。 | **非对称硬件特化布局 (`LHBNC`)**：<br/>通过 `customize_spec` 把 K/V 拆成两个外层大平面 (`[2, B, ...]`)；`PagedAttention.split_kv_cache` 进一步将 K 重塑为 **5D `x`-packed** `(B, H, D//x, N, x)`（16B 合并点积），将 V 重塑为 **转置 4D** `(B, H, D, N)`（沿序列连续加权）。 | 标准 4D `NHD`（任意 stride 兼容）。<br/>独创 **内联 Scale 雕刻术**：在 `customize_spec` 中给每个 head 尾部多塞 4B float32，用 `as_strided` 零拷贝切出 per-token-head 动态量化 Scale 视图。 |
| **2. 混合 Batch (Prefill + Decode) 调度策略** | **真·单核 Unified**：<br/>`reorder_batch_threshold=None`，一次 `flash_attn_varlen_func` 同时算完任意长度的混合请求。 | **不重排 + 两棒 GPU 掩码接力**：<br/>`reorder_batch_threshold=None`；第一棒 Triton `context_attention_fwd(skip_decode=True)` 只算 `q_len>1`；第二棒 HIP `paged_attention_rocm`（或 Triton 2D fallback）只算 `q_len==1`！ | **`TRITON_ATTN`**：单核 Unified（纯 Decode 小 Batch 切 3D，含 Prefill 走 2D）。<br/>**`TRITON_MLA`**：继承 `MLACommon`，设置 `reorder_batch_threshold=1` 强制重排拆开，Prefill 委托给 `mla/prefill/`，自己只写 `forward_mqa`。 |
| **3. 小 Batch Decode 的并行度不足 (Split-KV) 解法** | 沉入 C++ / CuTe 内核内部（FlashDecoding / FA3 Dynamic Split），在 `build()` 时通过 C++ `get_scheduler_metadata` 生成动态分块与信号量计划。 | 在 Python `chunked_prefill_paged_decode` 中按每 256 个 KV token 切一刀，每次动态 `torch.empty` 分配 `tmp_output`/`exp_sums`/`max_logits` 传给 `ops.paged_attention_rocm`。 | **`TRITON_ATTN`**：Builder 初始化时算好 `seq_threshold_3D = 128 // H_kv` 并预分配私有 16 段归约张量；小 Batch 时发 3D Grid + `reduce_segments`。<br/>**`TRITON_MLA`**：向全局共享 `WorkspaceManager` 申请 `num_kv_splits` 空间，调两阶段 `decode_attention_fwd`。 |
| **4. 缓存写入 (`do_kv_cache_update`) 对称性** | 统一调用 `reshape_and_cache_flash`。 | **双路径严格配对**：块大小 16/32 且内存紧凑时调 HIP C++ `ops.reshape_and_cache`；混合模型存在 padding 空隙或大块时同步切回步长感知的 `triton_reshape_and_cache_flash`。 | 普通模式调 `triton_reshape_and_cache_flash`；细粒度量化调 `triton_reshape_and_cache_flash_per_token_head_quant`。 |
| **5. 编译与 JIT 预热负担** | FA2/FA3 静态编译进 `.so`；FA4 是 CuTe-DSL 运行时 JIT，必须写 `FA4DenseAttentionKernel(VllmJitKernel)` 在启动期枚举形状 AOT 预编译，否则首请求卡顿。 | HIP 内核静态编译了有限宏模板（仅 `block_size` 16/32、`head_size` 64/128），超出模板范围靠运行时 Triton JIT 兜底。 | 全程依赖 Triton `@triton.jit` 惰性编译与 constexpr 死代码消除（未启用特性的指针传 `None` 省寄存器）。 |
| **6. CUDA Graph 捕获难点** | FA3 支持 `ALWAYS`，但必须预分配固定长 `scheduler_metadata` 并把多余槽位清零；FA2 因 `max_q=1` 特化只能报 `UNIFORM_BATCH`。 | 支持 `ALWAYS`；捕图时不仅要把 `seq_lens` 填 1 加速捕图，还必须 `query_start_loc.zero_()` 防止 prefix prefill 算子非法访存。 | `TRITON_ATTN` 支持 `ALWAYS`，需把 `seq_threshold_3D` 对齐到捕获档位，保证捕图和重放都走 2D 或都走 3D 同一条路！ |

---

## 七、实战指南：如何从零实现并接入一个新的 Attention Backend？

假设你要为一套新自研算子（例如自定义 CUDA/HIP C++ 核函数，或新的 Triton 变体算子 `MyCustomAttn`）在 vLLM V1 中开发后端，按以下 **5 步标准流程 + 6 条铁律** 即可平滑落地：

### 标准开发 5 步法

1. **第一步：确定继承基类（标准注意力 vs MLA）**
   - 若服务标准 MHA/GQA/MQA 模型：在 `vllm/v1/attention/backends/` 下新建 `my_attn.py`，实现四件套：
     - `MyAttentionBackend(AttentionBackend)`
     - `MyAttentionMetadata`（`@dataclass`）
     - `MyAttentionMetadataBuilder(AttentionMetadataBuilder[MyAttentionMetadata])`
     - `MyAttentionImpl(AttentionImpl[MyAttentionMetadata])`
   - 若服务 DeepSeek 类 MLA 模型且只需替换 Decode 核：直接参考 `mla/triton_mla.py`，继承 `MLACommonBackend` / `MLACommonMetadataBuilder` / `MLACommonImpl`，复写 `forward_mqa()` 即可（Prefill 和权重吸收自动白嫖父类！）。

2. **第二步：在 `MyAttentionBackend` 中诚实声明“能力边界”**
   - 设 `forward_includes_kv_cache_update = False`（推荐将写 Cache 与算 Attention 解耦）。
   - 准确填写 `supported_dtypes`、`supported_kv_cache_dtypes`、`get_supported_head_sizes()`、`get_supported_kernel_block_sizes()`（如 `[16, 32]` 或 `[MultipleOf(16)]`）以及 `supported_kv_cache_layouts()`（若内核只认 head-major 就返回 `(KVCacheLayout.LBHNC,)`）。
   - 若存在跨参数组合限制（例如“仅在 SM90 上支持 FP8”），重写 `supports_combination(...) -> str | None` 返回拒绝原因字符串，让平台 Selector 能安全降级而不崩溃。
   - 若你的内核需要特殊的页内打包字节数或 K/V 分平面，重写 `customize_spec(spec)`。

3. **第三步：在 `MyAttentionMetadataBuilder` 中规划 Batch 形态与持久化缓冲**
   - **决定是否需要拆分 Prefill/Decode**：
     - 如果你的内核是 Unified Varlen 核：保持 `reorder_batch_threshold = None`。
     - 如果你有独立的 Decode 专用核和 Prefill 核：在 `__init__` 中调用 `self._init_reorder_batch_threshold(1, supports_spec_as_decode=...)`，然后在 `build()` 中调用 `backends/utils.py:split_decodes_and_prefills(common_attn_metadata)` 拿到切分点 `num_decodes` / `num_decode_tokens`。
   - **分配临时空间**：凡是 Split-KV 归约缓冲、调度表等固定上限的 GPU 张量，要么在 Builder `__init__` 中按 `max_num_seqs` / `max_num_batched_tokens` 预分配，要么像 `triton_mla.py` 一样向 `current_workspace_manager()` 注册预留。
   - 诚实设置 `_cudagraph_support`（不确定时先从 `AttentionCGSupport.NEVER` 或 `UNIFORM_SINGLE_TOKEN_DECODE` 起步，验证无动态同步后再升到 `UNIFORM_BATCH` / `ALWAYS`）。

4. **第四步：实现 `MyAttentionImpl.do_kv_cache_update` 与 `forward`**
   - **必须处理 Profile Run 空元数据**：在 `forward()` 开头检查 `if attn_metadata is None: return output.fill_(0)`（EngineCore 启动测量峰值显存时会传 `None`！）。
   - **必须切片有效 Token**：启用 CUDA Graph 时传入的 `query` 和 `output` 带有尾部 Padding，务必对 `query[:attn_metadata.num_actual_tokens]` 和 `output[:attn_metadata.num_actual_tokens]` 操作，但最终 `return output`（返回完整切片前引用）。
   - **严格配对读写布局**：确保 `do_kv_cache_update` 写入 `kv_cache` 的维度转置/打包方式，与 `forward` 读取时的视图完全一致（尤其注意混合模型下 `kv_cache.stride(0)` 可能大于单块元素数，内核寻址务必乘真实 `stride` 而非硬编码 `block_id * block_elements`！）。

5. **第五步：注册后端并接入平台选择（零侵入或内置接入）**
   - **方式 A（外部插件/实验阶段零侵入接入）**：无需改 vLLM 源码，直接用 `registry.py` 提供的装饰器：
     ```python
     from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

     @register_backend(AttentionBackendEnum.CUSTOM)
     class MyAttentionBackend(AttentionBackend): ...
     ```
     启动时传 `--attention-config.backend CUSTOM` 即可调用！
   - **方式 B（合入主干自动优选）**：在 `registry.py:AttentionBackendEnum` 中新增枚举项（填完全限定类名字符串以保持懒加载），随后将枚举加入 `vllm/platforms/cuda.py` / `rocm.py` / `cpu.py` 的 `_get_backend_priorities()` 对应位置。

### 后端开发者 6 条黄金避坑铁律
1. **严禁在 `build()` 或 `forward()` 热路径触发隐式 GPU$\rightarrow$CPU 同步**：不要写 `.item()`、`.cpu()`、`torch.nonzero()`；需要 CPU 标量或数组时直接读 `common_attn_metadata.query_start_loc_cpu` 或 `seq_lens_cpu_upper_bound`。
2. **CUDA Graph 捕获期严禁动态改变分支或新分配状态张量**：捕图时 `build_for_cudagraph_capture` 最好把 `seq_lens` 临时填小（如 `fill_(1)`）避免按 `max_model_len` 空跑超时，但要确保不会改变 2D/3D 等内核选择分支。
3. **精简 `forward()` 中的 Python 侧张量视图操作**：在 Piecewise CUDA Graph 下，`Attention.forward` 运行在 Python Eager 模式，多写几个无意义的 `.view()` / `.slice()` 就会让 CPU 发射延迟超过 GPU 算子本身耗时。
4. **Padding 槽位安全防护**：`slot_mapping` 中值为 `-1` 的位置代表 CUDA Graph Padding Token，写缓存核函数遇到 `slot_id < 0` 必须直接 `return` 丢弃，否则写到 `kv_cache[-1]` 会触发静默内存损坏或 IMA 崩溃。
5. **未初始化 KV 尾部的 `0 * NaN = NaN` 陷阱**：物理块的最后几个未写满槽位可能残留 `NaN` 垃圾值；不能只对 `QK^T` 分数掩盖 `-inf`，在加载最后一个非满 Tile 的 `K` 和 `V` 时就必须加 `mask = token_idx < seq_len, other = 0.0`（参考 `chunked_prefill_paged_decode.py` 第 188 行）。
6. **跨卡 DCP 合并时的对数底数一致性 (`lse_base_on_e`)**：若你的内核为加速使用了 `exp2` 并返回以 $2$ 为底的 `LSE`（如 FlashInfer `trtllm-gen`），务必在 `Impl` 上设 `lse_base_on_e = False`，否则跨卡归约分母会静默算错！

---

## 八、白话全流程沙盘推演：用具体数字走完一次 `FlashAttention` 推理（分配 $\rightarrow$ 寻址 $\rightarrow$ 写 $\rightarrow$ 读与算）

为了彻底消除抽象概念带来的陌生感，我们用一个极简的**具体数字例子**，顺着真实源码行号从头走到尾：

### 0. 设定具体场景
- **微缩模型**：共 `2` 层 Llama，Query 头数 `num_heads = 8`，KV 头数 `num_kv_heads = 2`（即每 4 个 Q 头共享 1 个 KV 头），每个头向量长度 `head_dim = 128`（`bf16`）。
- **物理块（房间）配置**：每块可装 `block_size = 4` 个词的 KV，显存总共划出 `num_blocks = 10` 个房间（`Block 0 ~ 9`，其中 `Block 0` 保留给空填充）。
- **当前这一步同时进来的 2 个请求**：
  - **请求 0（老用户 Decode）**：之前已经聊了 **5 个老词**（前 4 个词装在 `Block 3` 的 0~3 号位，第 5 个词装在 `Block 7` 的 0 号位），本次刚输入 **1 个新词**（句中位置 `pos = 5`）。
  - **请求 1（新用户 Prefill）**：之前 **0 个词**，本次一次性输入 **3 个新词**（句中位置 `pos = 0, 1, 2`），调度器刚分给它空房间 `Block 2`。

---

### 第 0 幕（启动期只做一次）：显存是怎么分给每一层的？
- **代码路径**：`vllm/v1/worker/utils.py:allocate_kv_cache` $\rightarrow$ `vllm/v1/kv_cache_interface.py:create_kv_cache_views` $\rightarrow$ `bind_kv_cache_to_layers`。
- **实际动作**：
  1. `buf = torch.zeros(buf_size, dtype=torch.int8, device="cuda")`：一口气把整块空闲显存申请成一条连续的 `int8` 大字节数组。
  2. `torch.as_strided` 不拷贝数据，给第 0 层和第 1 层各切出一个 4D 张量视图挂载到 `layer.kv_cache`，形状为 **`[10(块), 2(KV头), 4(每块词数), 256(128个K + 128个V)]`**。

---

### 第 1 站（进模型前）：把新词拍扁成一排，算好 4 张“寻址小抄”
- **代码路径**：`vllm/v1/worker/block_table.py:ComputeSlotMappingKernel` $\rightarrow$ `vllm/v1/worker/gpu_model_runner.py:_prepare_inputs`。
- **实际动作**：
  把请求 0 的 `1` 个新词和请求 1 的 `3` 个新词首尾相接排成一列，共 **`4` 个新词**（`input_ids` 长度 4，`positions = [5, 0, 1, 2]`），同时生成 `CommonAttentionMetadata` 里的 4 张小抄：
  1. **`query_start_loc = [0, 1, 4]`**：切分新词——下标 `[0:1)` 归请求 0，下标 `[1:4)` 归请求 1。
  2. **`seq_lens = [6, 3]`**：总共要看几个词——请求 0 看 `5老 + 1新 = 6` 个词；请求 1 看 `3` 个词。
  3. **`block_table = [[3, 7], [2, 0]]`**：去哪几个房间找词——请求 0 去 `Block 3` 和 `Block 7`；请求 1 去 `Block 2`。
  4. **`slot_mapping = [29, 8, 9, 10]`**：本次这 4 个新词写到哪个一维绝对座位（公式：`物理块号 * 4 + 块内偏移`）：
     - 请求 0 的新词（`pos=5`）：落在页表第 `5//4=1` 格即 `Block 7` 的第 `5%4=1` 号位 $\rightarrow$ `7 * 4 + 1 = 29`；
     - 请求 1 的 3 个新词（`pos=0,1,2`）：落在 `Block 2` 的第 `0,1,2` 号位 $\rightarrow$ `2*4+0 = 8, 9, 10`。

---

### 第 2 站（进模型前）：构建 `FlashAttentionMetadata` 并挂上全局公告栏
- **代码路径**：`vllm/v1/attention/backends/flash_attn.py:FlashAttentionMetadataBuilder.build` $\rightarrow$ `set_forward_context`。
- **实际动作**：全模型不管有多少层，这一步只跑 **1 次**。把上面 4 张小抄打包成 `FlashAttentionMetadata`（在 H100 FA3 上顺手调用 C++ `get_scheduler_metadata` 为 GPU SM 分好工），然后放进全局线程上下文 `ForwardContext` 公告栏里。

---

### 第 3 站（进入第 0 层 Transformer）：只算这 4 个新词的 Q、K、V
- **代码路径**：`vllm/model_executor/models/llama.py:LlamaAttention.forward` $\rightarrow$ `vllm/model_executor/layers/attention/attention.py:Attention.forward`。
- **实际动作**：
  1. `[4, hidden_size]` 乘上 `qkv_proj` 权重矩阵并加上 RoPE 旋转编码，得到这 **4 个新词** 的：
     - `query`: `[4, 8, 128]`
     - `key`  : `[4, 2, 128]`（注意：请求 0 那 5 个老词的 K/V 绝不重算！）
     - `value`: `[4, 2, 128]`
  2. 申请空输出画布 `output = torch.empty([4, 8, 128])`，接着按顺序调用两个自定义算子：**先写缓存（第 4 站），再算注意力（第 5 站）**。

---

### 第 4 站（【写】KV Cache）：按座位号 `slot_mapping` 把新 K/V 对号入座
- **代码路径**：`attention.py:unified_kv_cache_update` $\rightarrow$ `flash_attn.py:do_kv_cache_update` $\rightarrow$ `csrc/libtorch_stable/cache_kernels.cu:reshape_and_cache_flash_kernel`。
- **实际动作**：
  1. 把本层的 `kv_cache` `[10, 2, 4, 256]` 零拷贝转置拆成 `key_cache` `[10, 4, 2, 128]` 和 `value_cache` `[10, 4, 2, 128]`。
  2. 启动 4 个 CUDA 线程块跑 `reshape_and_cache_flash_kernel`：
     - 0 号线程块读 `slot_mapping[0] = 29` $\rightarrow$ 算出 `29 / 4 = 7` 号房、`29 % 4 = 1` 号位 $\rightarrow$ 把 `key[0]`、`value[0]` 写进 `key_cache[7, 1]` 和 `value_cache[7, 1]`！
     - 1、2、3 号线程块同理，把请求 1 的 3 个词写进 `Block 2` 的 `0, 1, 2` 号位！
  3. **关键效果**：写完这一刻，物理仓库里已经装齐了**历史老词 + 本次新词**的全部 K 和 V！

---

### 第 5 站（【读 + 算】FlashAttention）：看着页表分块流式算出输出
- **代码路径**：`attention.py:unified_attention_with_output` $\rightarrow$ `flash_attn.py:FlashAttentionImpl.forward` $\rightarrow$ `vllm/vllm_flash_attn/flash_attn_interface.py:flash_attn_varlen_func` $\rightarrow$ C++ `_vllm_fa2_C.varlen_fwd` / `_vllm_fa3_C.fwd`。
- **实际动作**：
  把 `q` (`[4, 8, 128]`)、整座仓库 `key_cache`/`value_cache` (`[10, 4, 2, 128]`)、`cu_seqlens_q=[0,1,4]`、`seqused_k=[6,3]`、`block_table=[[3,7],[2,0]]` 一次性交给 GPU：
  - **算请求 0（`q[0]`，1 个词看 6 个词）**：
    Q 的 0~3 头配对 KV 的 0 头，4~7 头配对 KV 的 1 头。GPU 查 `block_table[0]=[3, 7]`，先从 `Block 3` 搬 4 个老词进片上高速 SRAM 算点积，再从 `Block 7` 搬前 2 个词（第 4 号老词 + 刚写入的第 5 号新词，后 2 个空位超出了 `seqused_k=6` 自动屏蔽），用 **Online Softmax** 边搬边修正最大值和加权和，直接把结果写进 `output[0]`！
  - **算请求 1（`q[1:4]`，3 个词看 3 个词）**：
    另一组 SM 同时查 `block_table[1]=[2, 0]` 从 `Block 2` 搬出 3 个词，按右下对齐下三角因果掩码（第 0 词只看 0，第 1 词看 0~1，第 2 词看 0~2）算出结果写进 `output[1:4]`！

---

### 第 6 站（出站循环）：投影、进 MLP、跑下一层、采样吐词
- `output` 变回 `[4, 1024]` 返回给 `LlamaAttention.forward`，乘 `o_proj` 后过残差与 MLP，再进入第 1 层重复第 3~5 站（直接复用同一份 `FlashAttentionMetadata`，只是读写第 1 层自己的 `kv_cache`）。
- 所有层跑完后，取出请求 0 的新词输出（第 `0` 行）和请求 1 最后一个词的输出（第 `3` 行）乘词表矩阵算出概率，各自吐出下一个生成的 Token！


flowchart TD
    S0["第0幕(启动): allocate_kv_cache<br/>包下整块显存，每层切出视图 [10房, 2头, 4床, 256]"] --> S1
    S1["第1站: GPUModelRunner._prepare_inputs<br/>4个新词拍扁成一排，算好4张小抄:<br/>cu_seqlens_q=[0,1,4], seqused_k=[6,3]<br/>block_table=[[3,7],[2,0]], slot_mapping=[29,8,9,10]"] --> S2
    S2["第2站: FlashAttentionMetadataBuilder.build<br/>全模型只打包1次 Metadata，挂上 ForwardContext 公告栏"] --> S3
    S3["第3站: LlamaAttention.forward<br/>只对本次 4 个新词算 qkv_proj + RoPE<br/>得到新 q[4,8,128], 新 k[4,2,128], 新 v[4,2,128]"] --> S4
    S4["第4站【写】: do_kv_cache_update -> reshape_and_cache_flash_kernel<br/>按 slot_mapping=[29,8,9,10] 把4个新词的 k,v<br/>分别塞进 7号房1号床 和 2号房0,1,2号床"] --> S5
    S5["第5站【读+算】: FlashAttentionImpl.forward -> flash_attn_varlen_func<br/>拿新 q[4,8,128]，按 block_table 去 3号/7号/2号房搬齐老+新 KV<br/>在片上 SRAM 流式做 Online Softmax 写入 output[4,8,128]"] --> S6
    S6["第6站: o_proj -> MLP -> 进入第1层重复第3~5站<br/>最后取第0行(请求0)和第3行(请求1)预测出下一个词!"]
