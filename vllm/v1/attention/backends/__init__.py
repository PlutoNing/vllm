
""" 
训练模型时定死的是【数学机制 / 模型结构】 模型训练好后，config.json 和权重就已经决定了它的数学公式与状态形态——
例如它是标准分组查询注意力（GQA，如 Llama/Qwen）、是否带滑动窗口（Sliding Window）、是否带 Attention Sinks，
还是 DeepSeek 的多头潜在注意力（MLA，把 KV 压缩为 576 维潜在向量），或是线性注意力（Mamba/GDN）。推理时绝不能
改变数学机制，否则计算结果不等价。

vLLM 推理启动时动态选择的是【硬件执行后端（Attention Backend）】 计算完全相同的数学公式（例如标准因果 GQA + 
Paged KV Cache），不同硬件上的最优并行切分（Tiling）、内存排布和硬件指令截然不同。vLLM 会在加载模型的每一层时，
结合 模型机制特征 + 运行时配置（如 FP8/NVFP4 KV 量化、块大小） + 当前计算硬件代际 动态挑选后端：

NVIDIA Hopper (SM90, 如 H100/H800)：标准 GQA 默认选 FLASH_ATTN（底层调异步 WGMMA+TMA 的 FA3）；MLA 
默认选 FLASH_ATTN_MLA / FLASHMLA。
NVIDIA Blackwell (SM100, 如 B200/GB200)：标准因果 GQA 默认选 FLASHINFER（底层走第五代 Tensor Core 的 
TensorRT-LLM trtllm-gen 内核）；MLA 默认选 FLASHINFER_MLA。
AMD Instinct (CDNA3/4, 如 MI300X/MI350)：标准 GQA 默认选 ROCM_ATTN（HIP C++ Decode + Triton Prefill）
或 AITER 算子库的 ROCM_AITER_FA / ROCM_AITER_UNIFIED_ATTN；MLA 选 ROCM_AITER_MLA。
CPU (x86 / ARM / RISC-V)：标准 GQA 选 CPU_ATTN（内部再按指令集自动分发 Intel AMX / AVX-512 / ARM NEON）；
MLA 在支持 Intel AMX 的至强 CPU 上自动选高性能 AMX_MLA，否则回退到参考版 CPU_MLA。
  """