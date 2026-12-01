# vLLM v0.6.1 CPU 调试环境

这组文件用于在当前 v0.6.1 源码上创建独立的 CPU 开发环境，并用随机权重
Llama 模型覆盖一次完整的离线推理链路。随机模型的输出没有语义，成功生成
token 才是验收目标。

## 一键创建并验证

前提：

- Linux x86_64，CPU 支持 AVX2 或 AVX512；
- Python 3.11；
- GCC/G++（建议 12.3 或更高）；
- Git、Python venv 和 `libnuma` 开发头文件；
- 能访问 PyPI、PyTorch CPU wheel 源和 Hugging Face。

在仓库根目录执行：

```bash
bash docs/notes/setup_cpu_env.sh
```

脚本默认创建：

```text
.venv-vllm-0.6.1-cpu
```

它不会覆盖已有目录，也不会改动现有 `.venv`。脚本会安装锁定依赖，从固定
commit 构建并静态链接 oneDNN 3.5.3，清理可能由其他分支遗留的扩展，以
editable 模式编译 v0.6.1 CPU 后端、验证扩展加载，最后运行
`cpu_smoke.py`。首次构建 oneDNN 会花几分钟。

如果只想构建、不下载模型：

```bash
RUN_SMOKE_TEST=0 bash docs/notes/setup_cpu_env.sh
```

控制并行编译数或改用另一个环境目录：

```bash
MAX_JOBS=4 \
VENV_DIR=.venv-vllm-0.6.1-cpu-debug \
bash docs/notes/setup_cpu_env.sh
```

## 后续运行与调试

```bash
source .venv-vllm-0.6.1-cpu/bin/activate
python docs/notes/cpu_smoke.py
```

模型和 revision 已固定为：

```text
hmellor/tiny-random-LlamaForCausalLM
9408c553e5c189a7dcdc5a5dbd2feb476b061759
```

默认只分配 1 GiB KV cache，并将 OpenMP 线程绑定到逻辑 CPU `0-7`。当前机器
有 48 个逻辑 CPU，因此该设置有效；换机器时可在命令行覆盖：

```bash
VLLM_CPU_OMP_THREADS_BIND=0-3 python docs/notes/cpu_smoke.py
```

## 可复现范围

`requirements-cpu-py311-x86_64.lock.txt` 固定 Python 包版本，适用范围是
Linux x86_64 + Python 3.11。virtualenv 本身包含绝对路径和本机编译产物，
不应提交或复制；脚本会在环境内生成 `vllm-build-info.txt`，记录源码 commit、
编译器、oneDNN commit、CPU flags、工作区状态和实际安装包。

CPU 扩展是按构建机器 ISA 编译的。AVX2 与 AVX512 主机即使使用相同 Python
依赖，扩展二进制也不会完全相同。
