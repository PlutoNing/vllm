# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
================================================================================
vllm/compilation/ 目录架构总览（聚焦 GPU (CUDA) 与 CPU 后端）
================================================================================

一、这个文件夹是干嘛的？
-----------------------
本目录是 vLLM V1 的【计算图编译（torch.compile）与静态图捕获（CUDA Graph）引擎】。
主要解决 LLM 推理中的两大核心性能问题：
  1. 消除 Python 逐层解释器发射算子的 CPU 开销，并在图级别做跨算子自动融合
     （如 RMSNorm + 量化、SiLU_Mul + 量化、QKNorm + RoPE、AllReduce + RMSNorm 等）。
  2. 解决传统 CUDA Graph 无法捕获动态 Attention（页表寻址、变长 Chunked Prefill）的痛点：
     通过【分段编译与分段静态图（Piecewise Compilation & Piecewise CUDAGraph）】，以
     Attention 算子为切分点，把前后的稠密层（Linear/MLP/Norm）切成静态图捕获重放，而中间的
     Attention 按需灵活执行；当遇到纯 Decode 批次时，再叠加最外层【整图 FULL CUDAGraph】一键重放。

二、什么时候会用到？（三种运行场景对照）
---------------------------------------
1. 开启 `enforce_eager=True`（或 `-O0` / `-cc.mode=none -cc.cudagraph_mode=none`）：
   - `CompilationMode.NONE` + `CUDAGraphMode.NONE`。
   - **整个目录逻辑全部旁路跳过**，模型直接执行原生 PyTorch `nn.Module.forward()`。
   - 适用场景：单步断点调试模型源码、快速验证功能。

2. CPU 后端默认运行（见 `vllm/platforms/cpu.py`）：
   - 自动降级为 `CompilationMode.DYNAMO_TRACE_ONCE` + `backend="inductor"` + `CUDAGraphMode.NONE`
     （若启用了 LoRA 则自动退回 `NONE`）。
   - **仅使用本目录的前端入口**：`decorators.py` -> `wrapper.py`（配合 `monitor.py` / `counter.py`）。
   - 原理：CPU 没有 CUDA Graph，不需要分段切图；在 `CPUModelRunner.warming_up_model()` 跑一次
     `profile_run()` 时触发单次无 Guard 的 Dynamo 整图追踪，直接交给 PyTorch 原生 Inductor
     生成 C++/OpenMP 融合代码，后续所有 Step 直接复用该编译产物。
   - **CPU 完全不用**：`backends.py`、`piecewise_backend.py`、`passes/`、`cuda_graph.py` 等。

3. GPU (CUDA) 后端默认运行（默认优化等级 `-O2`）：
   - 默认启用 `CompilationMode.VLLM_COMPILE` + `CUDAGraphMode.FULL_AND_PIECEWISE`。
   - **本目录全链路启用**（模型编译 + 自定义融合 Pass + 落盘缓存 + 内外双层 CUDA Graph）。

三、调用层次与核心工作流（从启动到推理）
---------------------------------------
[阶段 1：模型定义与实例化期]（CPU & GPU 共用）
  `@support_torch_compile` (decorators.py，装饰在 Qwen2Model / LlamaModel 等主干类上)
    └─> 动态改写模型类继承关系，混入 `TorchCompileWithNoGuardsWrapper` (wrapper.py)
        └─> 标记第 0 维 `num_tokens` 为动态维度，并用 `torch.compile(fullgraph=True)` 包装 `forward`，
            同时过滤掉 Dynamo Guards（确保整个生命周期只触发一次 Dynamo 追踪，绝不因变长重编译）。

[阶段 2：首次前向编译期]（Worker 显存 Profiling / Warmup 首次调用模型时触发）
  ├─ CPU 路径：直接进入 PyTorch 原生 `"inductor"` 编译整张 FX 图 -> 返回可执行函数。
  └─ GPU 路径（`VllmBackend.__call__` in `backends.py`）：
       1) 计算环境/配置/源码 Hash，初始化 `~/.cache/vllm/torch_compile_cache/` (backends.py / caching.py)
       2) `split_graph()` + `partition_rules.py`：在 `unified_attention` 等动态算子处切开 FX 图：
          拆成 `[纯计算子图 0] -> [Attention] -> [纯计算子图 2] -> ...`
       3) `PiecewiseCompileInterpreter` 遍历每个纯计算子图：
          ├─ 包装为 `PiecewiseBackend` (piecewise_backend.py)：负责按通用动态形状及特定 `compile_sizes`
          │  调用 `CompilerManager` -> `InductorAdaptor` (compiler_interface.py) 执行 Inductor 编译；
          │  编译期间通过 `PostGradPassManager` (passes/pass_manager.py) 执行 GPU 算子融合与 IR Lowering。
          └─ 若启用分段图，再在每个 `PiecewiseBackend` 外套一层内层 `CUDAGraphWrapper(PIECEWISE)` (cuda_graph.py)。
       4) `codegen.py` 将切分后的顶层串联骨架图生成纯 Python 函数（消除 FX 解释器开销并尽早 `del` 中间张量）。

[阶段 3：GPU 预热与 CUDA Graph 录制期]（仅 GPU，`GPUWorker.compile_or_warm_up_model`）
  ├─ `GPUModelRunner` 在整个 `self.model` 最外层再套一层 `CUDAGraphWrapper(FULL)` (cuda_graph.py)
  │  （若开启实验开关 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`，则改套 `BreakableCUDAGraphWrapper`）。
  └─ `capture_model()` 从大到小遍历 `cudagraph_capture_sizes`，把各档位 Batch 尺寸录制进共享显存池。

[阶段 4：线上每步 `execute_model` 推理期]
  ├─ CPU：无 Guard 直调阶段 2 编译好的 Inductor C++/OMP 函数。
  └─ GPU：由 `CudagraphDispatcher` 判定当前 Batch 特征：
       - 纯 Decode 且尺寸命中捕获表 -> 外层 `CUDAGraphWrapper(FULL)` 整图一键 Replay（内层自动直通）；
       - 含 Chunked Prefill 混合批次 -> 外层直通，各稠密子图走内层 `CUDAGraphWrapper(PIECEWISE)` Replay
         （超长尺寸则走 `PiecewiseBackend` 动态 Inductor 函数），中间的 Attention 算子走 Eager 执行。

四、目录文件速查清单
-------------------
* [CPU + GPU 共用]
  - `decorators.py`         : `@support_torch_compile` 入口装饰器，自动识别动态维度并注入编译包装器。
  - `wrapper.py`            : `TorchCompileWithNoGuardsWrapper`，去除 Dynamo Guards 实现“只追踪一次”。
  - `monitor.py`            : 编译与预热耗时统计、depyf 调试产物导出、非法时机 CUDAGraph 捕获拦截。
  - `counter.py`            : `compilation_counter` 全局编译与图捕获次数统计器。

* [仅 GPU `VLLM_COMPILE` 图切分、编译与缓存]
  - `backends.py`           : `VllmBackend` / `CompilerManager` / `split_graph`，分段编译总控中枢。
  - `partition_rules.py`    : 定义哪些算子（如 Attention）作为计算图切分边界。
  - `piecewise_backend.py`  : `PiecewiseBackend`，单个切分后纯计算子图的多尺寸编译与运行期按形状派发。
  - `compiler_interface.py` : 底层编译器适配接口（`InductorAdaptor` / `InductorStandaloneAdaptor`）。
  - `codegen.py`            : 为切分后的顶层缝合图生成零解释开销、带显存及时释放（`del`）的 Python 函数。
  - `caching.py`            : AOT / Standalone 编译产物的序列化落盘与跨层内容哈希去重。
  - `passes/`               : 挂载到 Inductor 的自定义 FX 图优化 Pass（GPU 算子融合、IR 降级、拷贝消除）。

* [仅 GPU 静态图（CUDA Graph）捕获与重放]
  - `base_static_graph.py`  : 静态图包装器的抽象协议定义 `AbstractStaticGraphWrapper`。
  - `cuda_graph.py`         : `CUDAGraphWrapper`，核心的 FULL / PIECEWISE CUDA Graph 录制、重放与统计。
  - `breakable_cudagraph.py`: 可选实验方案，基于流捕获运行时断点（而非 FX 预切图）实现分段 CUDA Graph。
"""
