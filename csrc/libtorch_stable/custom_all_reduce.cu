#include "torch_utils.h"

#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/csrc/stable/device.h>

#include "custom_all_reduce.cuh"

/*
 * 自定义 AllReduce 与跨进程 CUDA/HIP IPC 缓冲区管理的 LibTorch Stable ABI 绑定实现。
 * 供 Python 层 vllm._custom_ops (custom_all_reduce.py) 调用，用 64 位有符号整数 fptr_t 跨语言传递 C++ 对象与设备裸指针。
 */
using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

/*
 * 创建底层 vllm::CustomAllreduce 实例并返回其堆对象地址句柄：
 * fake_ipc_ptrs 为全组各卡 meta_ptrs 的设备地址列表（头部为 Signal 栅栏区，后部为 2-stage 临时缓冲区），
 * rank_data 为本卡私有的 8MB RankData 设备端指针槽位池。
 */
fptr_t init_custom_ar(const std::vector<fptr_t>& fake_ipc_ptrs,
                      torch::stable::Tensor& rank_data, int64_t rank,
                      bool fully_connected) {
  int world_size = fake_ipc_ptrs.size();
  if (world_size > vllm::kMaxCustomCollectiveRanks)
    throw std::invalid_argument("world size > 16 is not supported");
  if (world_size % 2 != 0)
    throw std::invalid_argument("Odd num gpus is not supported for now");
  if (rank < 0 || rank >= world_size)
    throw std::invalid_argument("invalid rank passed in");

  vllm::Signal* ipc_ptrs[vllm::kMaxCustomCollectiveRanks];
  for (int i = 0; i < world_size; i++) {
    ipc_ptrs[i] = reinterpret_cast<vllm::Signal*>(fake_ipc_ptrs[i]);
  }
  return (fptr_t) new vllm::CustomAllreduce(
      ipc_ptrs, rank_data.mutable_data_ptr(), rank_data.numel(), rank,
      world_size, fully_connected);
}

/*
 * 弱连续（Weak Contiguous）校验函数：
 * 因为底层归约核函数把张量视为没有跨步空洞的一维平坦数组逐元素相加（不关心多维逻辑排列顺序），
 * 所以除了标准连续张量外，对连续切片再做维度置换（如 A[1:].permute(2, 0, 1)，底层元素依然紧密占满 [data_ptr, data_ptr + nbytes) 区间）同样合法，
 * 只需校验底层 Storage 剩余字节数恰好等于逻辑元素总字节数（注意调用方所有卡上的置换方式必须一致）。
 */
bool _is_weak_contiguous(torch::stable::Tensor& t) {
  if (t.is_contiguous()) {
    return true;
  }
  int64_t storage_nbytes = 0;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_storage_size(t.get(), &storage_nbytes));
  return storage_nbytes - t.storage_offset() * t.element_size() ==
         static_cast<int64_t>(t.numel() * t.element_size());
}

/*
 * 执行非原地跨卡自定义 AllReduce 的 C++ 算子入口（由 Python CustomAllreduce.all_reduce 调用）：
 *   - 当 _reg_buffer != 0（Eager 模式）：输入张量 inp 来自普通分配器尚未跨卡映射，先在当前计算流上发起异步 cudaMemcpyAsync
 *     将其拷入构造期已注册好 IPC 映射的静态缓冲区 reg_buffer，再对 reg_buffer 启动核函数；
 *   - 当 _reg_buffer == 0（CUDA Graph 录制期）：跳过拷贝，直接将 inp 自身的设备指针传给 fa->allreduce 记录零拷贝槽位。
 */
void all_reduce(fptr_t _fa, torch::stable::Tensor& inp,
                torch::stable::Tensor& out, fptr_t _reg_buffer,
                int64_t reg_buffer_sz_bytes) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  const torch::stable::accelerator::DeviceGuard device_guard(
      inp.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(inp.get_device_index());

  STD_TORCH_CHECK((inp.scalar_type()) == (out.scalar_type()));
  STD_TORCH_CHECK((inp.numel()) == (out.numel()));
  STD_TORCH_CHECK(_is_weak_contiguous(out));
  STD_TORCH_CHECK(_is_weak_contiguous(inp));
  auto input_size = inp.numel() * inp.element_size();
  auto reg_buffer = reinterpret_cast<void*>(_reg_buffer);
  if (reg_buffer) {
    STD_TORCH_CHECK((input_size) <= (reg_buffer_sz_bytes));
    STD_CUDA_CHECK(cudaMemcpyAsync(reg_buffer, inp.const_data_ptr(), input_size,
                                   cudaMemcpyDeviceToDevice, stream));
  } else {
    reg_buffer = inp.mutable_data_ptr();
  }
  switch (out.scalar_type()) {
    case torch::headeronly::ScalarType::Float: {
      fa->allreduce<float>(stream, reinterpret_cast<float*>(reg_buffer),
                           reinterpret_cast<float*>(out.mutable_data_ptr()),
                           out.numel());
      break;
    }
    case torch::headeronly::ScalarType::Half: {
      fa->allreduce<half>(stream, reinterpret_cast<half*>(reg_buffer),
                          reinterpret_cast<half*>(out.mutable_data_ptr()),
                          out.numel());
      break;
    }
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case torch::headeronly::ScalarType::BFloat16: {
      fa->allreduce<nv_bfloat16>(
          stream, reinterpret_cast<nv_bfloat16*>(reg_buffer),
          reinterpret_cast<nv_bfloat16*>(out.mutable_data_ptr()), out.numel());
      break;
    }
#endif
    default:
      throw std::runtime_error(
          "custom allreduce only supports float32, float16 and bfloat16");
  }
}

/* 销毁 C++ CustomAllreduce 实例（触发其析构函数关闭动态打开的对端 IPC 内存句柄）。 */
void dispose(fptr_t _fa) {
  delete reinterpret_cast<vllm::CustomAllreduce*>(_fa);
}

/* 返回单个 Signal 栅栏结构体的字节大小，供 Python 层计算 meta_ptrs 缓冲区总容量。 */
int64_t meta_size() { return sizeof(vllm::Signal); }

/* 将已跨卡共享的一组设备地址（如 buffer_ptrs 或 MNNVL 单播基址）注册进设备端 RankData 表。 */
void register_buffer(fptr_t _fa, const std::vector<fptr_t>& fake_ipc_ptrs) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  STD_TORCH_CHECK(fake_ipc_ptrs.size() == fa->world_size_);
  void* ipc_ptrs[vllm::kMaxCustomCollectiveRanks];
  for (int i = 0; i < fake_ipc_ptrs.size(); i++) {
    ipc_ptrs[i] = reinterpret_cast<void*>(fake_ipc_ptrs[i]);
  }
  fa->register_buffer(ipc_ptrs);
}

/* 导出 CUDA Graph 录制期间收集的 IPC 句柄字节流（转为 int64 数组适配稳定绑定接口）与段内字节偏移列表。 */
std::tuple<std::vector<int64_t>, std::vector<int64_t>>
get_graph_buffer_ipc_meta(fptr_t _fa) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  auto [handle, offsets] = fa->get_graph_buffer_ipc_meta();
  std::vector<int64_t> bytes(handle.begin(), handle.end());
  return std::make_tuple(bytes, offsets);
}

/* 接收全组广播收集齐的 CUDA Graph IPC 句柄与偏移列表，打开对端映射并回填设备端指针表。 */
void register_graph_buffers(fptr_t _fa,
                            const std::vector<std::vector<int64_t>>& handles,
                            const std::vector<std::vector<int64_t>>& offsets) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  std::vector<std::string> bytes;
  bytes.reserve(handles.size());
  for (int i = 0; i < handles.size(); i++) {
    bytes.emplace_back(handles[i].begin(), handles[i].end());
  }
  bytes.reserve(handles.size());
  fa->register_graph_buffers(bytes, offsets);
}

/*
 * 在当前 GPU 上分配一块独立物理显存清零后导出其跨进程 IPC 句柄（存入一维 CPU ByteTensor 返回）：
 *   1. 临时切换线程捕获模式为 cudaStreamCaptureModeRelaxed，允许在外部流处于捕获态时安全执行 cudaMalloc；
 *   2. 在 AMD ROCm 平台上必须使用 hipExtMallocWithFlags(..., hipDeviceMallocUncached) 分配细粒度非缓存显存，
 *      否则 MI200/MI300 GPU 轮询 Signal 标志位时会一直读到本地陈旧的二级缓存副本而死锁；
 *   3. 同步清零整块显存后调用 cudaIpcGetMemHandle 生成可序列化的 IPC 句柄供 Python Gloo 组广播。
 */
std::tuple<fptr_t, torch::stable::Tensor> allocate_shared_buffer_and_handle(
    int64_t size) {
  int device_index;
  STD_CUDA_CHECK(cudaGetDevice(&device_index));
  const torch::stable::accelerator::DeviceGuard device_guard(device_index);
  void* buffer;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const cudaStream_t stream = get_current_cuda_stream(device_index);
  STD_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));

#if defined(USE_ROCM)
  STD_CUDA_CHECK(
      hipExtMallocWithFlags((void**)&buffer, size, hipDeviceMallocUncached));
#else
  STD_CUDA_CHECK(cudaMalloc((void**)&buffer, size));
#endif
  STD_CUDA_CHECK(cudaMemsetAsync(buffer, 0, size, stream));
  STD_CUDA_CHECK(cudaStreamSynchronize(stream));
  STD_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));

  auto handle = torch::stable::empty(
      {static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))},
      torch::headeronly::ScalarType::Byte, std::nullopt,
      torch::stable::Device(torch::stable::DeviceType::CPU));
  STD_CUDA_CHECK(cudaIpcGetMemHandle(
      (cudaIpcMemHandle_t*)handle.mutable_data_ptr(), buffer));

  return std::make_tuple(reinterpret_cast<fptr_t>(buffer), handle);
}

/* 在本卡上打开对端传来的 IPC 内存句柄 ByteTensor，启用 P2P 延迟页表映射并返回映射后的设备虚拟地址。 */
fptr_t open_mem_handle(torch::stable::Tensor& mem_handle) {
  void* ipc_ptr;
  STD_CUDA_CHECK(cudaIpcOpenMemHandle(
      (void**)&ipc_ptr,
      *((const cudaIpcMemHandle_t*)mem_handle.const_data_ptr()),
      cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<fptr_t>(ipc_ptr);
}

/* 释放由 allocate_shared_buffer_and_handle 分配的本卡物理显存。 */
void free_shared_buffer(fptr_t buffer) {
  STD_CUDA_CHECK(cudaFree(reinterpret_cast<void*>(buffer)));
}
