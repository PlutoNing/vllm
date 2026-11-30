#pragma once

#include "custom_collective_common.cuh"

namespace vllm {

/*
 * 单阶段（1-Stage / Oneshot）跨卡直接归约核函数：
 *   - 执行流程：入口栅栏对齐 -> 每张卡各自通过 P2P 直接拉取全部 ngpus 张卡的完整输入向量包按固定 rank 0..ngpus-1 顺序在 FP32 寄存器中累加写出 -> 末尾轻量退出栅栏；
 *   - 带宽与延迟权衡：只需一次跨卡数据往返和两次轻量 volatile 栅栏，延迟最低，且所有卡累加顺序严格一致（输出逐位相同）；
 *     但每张卡都读取了 (ngpus - 1) 份完整数据，跨卡总流量为 ngpus * (ngpus - 1) * S，因此默认用于 TP=2 全尺寸，或 TP=4 (<512KB) / TP=8 (<256KB) 的小张量。
 */
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  /* 先从设备全局显存拷贝一次 16 路指针结构到线程私有寄存器，且保持 ptrs[0..ngpus-1] 原始顺序以确保各卡浮点加法逐位一致。 */
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  /* 网格跨步循环（Grid-Stride Loop）：每个 idx 代表一个 16 字节向量包（P）。 */
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

/* 跳过 meta_ptrs[target] 头部的 Signal 结构体，定位紧随其后的 2-stage 中间归约结果缓冲区起始地址。 */
template <typename P>
DINLINE P* get_tmp_buf(Signal* sg) {
  return (P*)(((Signal*)sg) + 1);
}

/*
 * 两阶段（2-Stage / Twoshot：ReduceScatter + AllGather）跨卡带宽优化归约核函数：
 *   - 阶段 1（ReduceScatter）：将总包数 size 均分为 ngpus 份（余数并入最后一张卡），每张卡仅跨卡拉取并归约属于自己负责的那 1/ngpus 区间写入本地 IPC 共享区 tmp_out；
 *   - 中间栅栏：调用带 release/acquire 系统内存序的 barrier_at_end<ngpus, false>，确保各卡写完的 tmp_out 对全组可见；
 *   - 阶段 2（AllGather）：每张卡从其余所有卡的 tmps[i] 拉取已归约好的 1/ngpus 片段拼入本地最终输出 result（全系统总跨卡流量降至 2 * (ngpus - 1) * S，适合中大张量）。
 *   - 线程号严格配对细节：阶段 1 负责计算偏移 idx 的全局线程 tid，在阶段 2 同样负责跨卡读取各分片内的相同相对偏移 idx，保证同号 CTA 栅栏刚好覆盖对应数据的可见性。
 */
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  int part = size / ngpus;
  int start = rank * part;
  int end = rank == ngpus - 1 ? size : start + part;
  int largest_part = part + size % ngpus;
  const P* ptrs[ngpus];
  P* tmps[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    /* 按 (rank + i) % ngpus 错峰重排读取顺序，分散多卡并发拉取时的 NVLink 源端争用；tmps[0] 即本卡自己的中间输出区。 */
    int target = (rank + i) % ngpus;
    ptrs[i] = (const P*)_dp->ptrs[target];
    tmps[i] = get_tmp_buf<P>(sg.signals[target]);
  }
  auto tmp_out = tmps[0];
  barrier_at_start<ngpus>(sg, self_sg, rank);

  /* 第一阶段：仅归约本卡负责的 [start, end) 区间并写入本地 IPC 中间缓冲 tmp_out。 */
  for (int idx = start + tid; idx < end; idx += stride) {
    tmp_out[idx - start] = packed_reduce<P, ngpus, A>(ptrs, idx);
  }
  barrier_at_end<ngpus>(sg, self_sg, rank);

  /* 第二阶段：从全组各卡的中间缓冲 tmps[i] 收集拼齐完整输出（注意本核函数末尾无需再加退出栅栏，因为下一轮入口栅栏会确保旧轮次读取已完成）。 */
  for (int idx = tid; idx < largest_part; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; i++) {
      int gather_from_rank = ((rank + i) % ngpus);
      if (gather_from_rank == ngpus - 1 || idx < part) {
        int dst_idx = gather_from_rank * part + idx;
        ((P*)result)[dst_idx] = tmps[i][idx];
      }
    }
  }
}

using IPC_KEY = std::array<uint8_t, sizeof(cudaIpcMemHandle_t)>;
static_assert(sizeof(IPC_KEY) == sizeof(cudaIpcMemHandle_t));
static_assert(alignof(IPC_KEY) == alignof(cudaIpcMemHandle_t));

/*
 * C++ 端自定义集体通信状态与 CUDA Graph 零拷贝 IPC 地址表管理器。
 * 该类不拥有静态设备缓冲区的生命周期（meta_ptrs / buffer_ptrs / rank_data 均由外层 Python CustomAllreduce 分配并传入），
 * 但负责管理动态打开的对端 CUDA Graph 激活内存池 IPC 映射句柄（ipc_handles_）并在析构时调用 cudaIpcCloseMemHandle 关闭。
 */
class CustomAllreduce {
 public:
  int rank_;
  int world_size_;
  bool fully_connected_;

  RankSignals sg_;
  /* 已注册的本卡设备指针 -> 设备端 RankData 槽位地址的查找表（Eager 模式与 MNNVL 缓冲通过此表查出 16 路对端指针）。 */
  std::unordered_map<void*, RankData*> buffers_;
  Signal* self_sg_;

  /*
   * 支持 CUDA Graph 零拷贝跨卡直读的延迟回填状态：
   *   - 录制 CUDA Graph 时，激活张量由本卡图私有池现场分配，录制当下尚无法得知其他卡对应张量的地址，而图节点录制的核函数参数指针必须固定；
   *   - 因此在录制每次 allreduce 时，预先把当前游标 d_rank_data_base_ + offset 作为固定核函数参数录进图中，并将本卡输入指针存入 graph_unreg_buffers_；
   *   - 待整张图录制结束（尚未重放前），Python 层调用 get_graph_buffer_ipc_meta 导出句柄、跨卡交换后再调 register_graph_buffers，
   *     一次性将全组真实 P2P 地址拷入 d_rank_data_base_ 预留的那片显存中，后续重放 CUDA Graph 时核函数解引用该槽位即可读到真实对端地址。
   */
  RankData *d_rank_data_base_, *d_rank_data_end_;
  std::vector<void*> graph_unreg_buffers_;
  /* 64/128B IPC 句柄字节串 -> 已映射进本卡地址空间的基地址缓存，防止同一个底层大内存池块被成百上千个子张量重复调用 cudaIpcOpenMemHandle。 */
  std::map<IPC_KEY, char*> ipc_handles_;

  CustomAllreduce(Signal** signals, void* rank_data, size_t rank_data_sz,
                  int rank, int world_size, bool fully_connected = true)
      : rank_(rank),
        world_size_(world_size),
        fully_connected_(fully_connected),
        self_sg_(signals[rank]),
        d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
        d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData)) {
    for (int i = 0; i < world_size_; i++) {
      sg_.signals[i] = signals[i];
    }
  }

  /* 打开对端 IPC 内存句柄并返回映射后的本卡设备基指针（若同一物理段句柄已打开过则直接命中 ipc_handles_ 缓存复用）。 */
  char* open_ipc_handle(const void* ipc_handle) {
    auto [it, new_handle] =
        ipc_handles_.insert({*((IPC_KEY*)ipc_handle), nullptr});
    if (new_handle) {
      char* ipc_ptr;
      CUDACHECK(cudaIpcOpenMemHandle((void**)&ipc_ptr,
                                     *((const cudaIpcMemHandle_t*)ipc_handle),
                                     cudaIpcMemLazyEnablePeerAccess));
      it->second = ipc_ptr;
    }
    return it->second;
  }

  /*
   * 导出最近一次 CUDA Graph 录制期间收集的所有未注册激活张量的底层分配段 IPC 句柄与段内字节偏移：
   * 驱动层关键约束：PyTorch 缓存分配器将一次大 cudaMalloc（起始地址 base_ptr）切分为许多小张量（ptr = base_ptr + offset），
   * 而 cudaIpcGetMemHandle 只能针对底层物理分配起点 base_ptr 生成句柄，因此必须先用 cuPointerGetAttribute 反查出 base_ptr，
   * 导出 base_ptr 的 IPC 句柄并单独记录偏移量 ptr - base_ptr，由对端打开 base_ptr 后再加上该偏移还原精确的张量地址。
   */
  std::pair<std::string, std::vector<int64_t>> get_graph_buffer_ipc_meta() {
    auto num_buffers = graph_unreg_buffers_.size();
    auto handle_sz = sizeof(cudaIpcMemHandle_t);
    std::string handles(handle_sz * num_buffers, static_cast<char>(0));
    std::vector<int64_t> offsets(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto ptr = graph_unreg_buffers_[i];
      void* base_ptr;
      if (cuPointerGetAttribute(&base_ptr, rangeStartAddrAttr,
                                (CUdeviceptr)ptr) != CUDA_SUCCESS)
        throw std::runtime_error("failed to get pointer attr");
      CUDACHECK(cudaIpcGetMemHandle(
          (cudaIpcMemHandle_t*)&handles[i * handle_sz], base_ptr));
      offsets[i] = ((char*)ptr) - ((char*)base_ptr);
    }
    return std::make_pair(handles, offsets);
  }

  void check_rank_data_capacity(size_t num = 1) {
    if (d_rank_data_base_ + num > d_rank_data_end_)
      throw std::runtime_error(
          "Rank data buffer is overflowed by " +
          std::to_string(d_rank_data_base_ + num - d_rank_data_end_));
  }

  /* 将构造期已经跨卡共享好的静态缓冲区指针数组写入设备端 d_rank_data_base_ 下一槽位，并登记到主机侧查找表 buffers_。 */
  void register_buffer(void** ptrs) {
    check_rank_data_capacity();
    RankData data;
    for (int i = 0; i < world_size_; i++) {
      data.ptrs[i] = ptrs[i];
    }
    auto d_data = d_rank_data_base_++;
    CUDACHECK(
        cudaMemcpy(d_data, &data, sizeof(RankData), cudaMemcpyHostToDevice));
    buffers_[ptrs[rank_]] = d_data;
  }

  /*
   * 在 CUDA Graph 录制完毕后，用全组汇总来的 handles 与 offsets 构造完整的 RankData 数组，
   * 一次性拷入录制期预留的设备端槽位区间 [d_rank_data_base_, d_rank_data_base_ + num_buffers) 并推进基址游标。
   * 注意此处故意不对相同地址去重合并槽位：以防极少数情况下某张卡复用了上一层内存地址而另一张卡分配了新地址导致配对错位。
   */
  void register_graph_buffers(
      const std::vector<std::string>& handles,
      const std::vector<std::vector<int64_t>>& offsets) {
    auto num_buffers = graph_unreg_buffers_.size();
    check_rank_data_capacity(num_buffers);
    std::vector<RankData> rank_data(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto self_ptr = graph_unreg_buffers_[i];
      auto& rd = rank_data[i];
      for (int j = 0; j < world_size_; j++) {
        if (j != rank_) {
          char* handle =
              open_ipc_handle(&handles[j][i * sizeof(cudaIpcMemHandle_t)]);
          handle += offsets[j][i];
          rd.ptrs[j] = handle;
        } else {
          rd.ptrs[j] = self_ptr;
        }
      }
    }
    CUDACHECK(cudaMemcpy(d_rank_data_base_, rank_data.data(),
                         sizeof(RankData) * num_buffers,
                         cudaMemcpyHostToDevice));
    d_rank_data_base_ += num_buffers;
    graph_unreg_buffers_.clear();
  }

  /*
   * 向指定 CUDA Stream 发射 1-stage 或 2-stage 自定义 AllReduce 核函数：
   *   1. 校验输入元素个数能凑成完整的 16 字节向量包 P；
   *   2. 查询当前 stream 是否正在录制 CUDA Graph：若正在录图则预留下一个 d_rank_data_base_ 槽位并将 input 压入待注册队列；
   *      若非录图（Eager 模式，外层已拷入静态中转区）则直接从 buffers_ 字典查出预注册槽位；
   *   3. 按组大小与张量字节数选择核函数（支持通过环境变量 VLLM_CUSTOM_ALLREDUCE_ALGO 强制指定）：
   *      双卡始终走 1-stage；4 卡 <512KB 或 8 卡 <256KB 走低延迟 1-stage，更大尺寸自动切换为省带宽的 2-stage。
   */
  template <typename T>
  void allreduce(cudaStream_t stream, T* input, T* output, int size,
                 int threads = 512, int block_limit = defaultBlockLimit) {
    auto d = packed_t<T>::P::size;
    if (size % d != 0)
      throw std::runtime_error(
          "custom allreduce currently requires input length to be multiple "
          "of " +
          std::to_string(d));
    if (block_limit > kMaxBlocks)
      throw std::runtime_error("max supported block limit is " +
                               std::to_string(kMaxBlocks) + ". Got " +
                               std::to_string(block_limit));

    RankData* ptrs;
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusActive) {
      ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(input);
    } else {
      auto it = buffers_.find(input);
      if (it == buffers_.end())
        throw std::runtime_error(
            "buffer address " +
            std::to_string(reinterpret_cast<uint64_t>(input)) +
            " is not registered!");
      ptrs = it->second;
    }

    size /= d;
    auto bytes = size * sizeof(typename packed_t<T>::P);
    int blocks = std::min(block_limit, (size + threads - 1) / threads);

    const char* env_algo = std::getenv("VLLM_CUSTOM_ALLREDUCE_ALGO");
    bool force_1stage = false;
    bool force_2stage = false;
    if (env_algo != nullptr) {
      if (std::strcmp(env_algo, "1stage") == 0 ||
          std::strcmp(env_algo, "oneshot") == 0) {
        force_1stage = true;
      } else if (std::strcmp(env_algo, "2stage") == 0 ||
                 std::strcmp(env_algo, "twoshot") == 0) {
        force_2stage = true;
      } else {
        throw std::runtime_error(
            "Invalid VLLM_CUSTOM_ALLREDUCE_ALGO: " + std::string(env_algo) +
            ". Valid values: 1stage, oneshot, 2stage, twoshot");
      }
    }

#define KL(ngpus, name)                                                       \
  name<T, ngpus><<<blocks, threads, 0, stream>>>(ptrs, sg_, self_sg_, output, \
                                                 rank_, size);
#define REDUCE_CASE(ngpus)                              \
  case ngpus: {                                         \
    if (force_1stage) {                                 \
      KL(ngpus, cross_device_reduce_1stage);            \
    } else if (force_2stage) {                          \
      KL(ngpus, cross_device_reduce_2stage);            \
    } else {                                            \
      if (world_size_ == 2) {                           \
        KL(ngpus, cross_device_reduce_1stage);          \
      } else if (fully_connected_) {                    \
        if ((world_size_ <= 4 && bytes < 512 * 1024) || \
            (world_size_ <= 8 && bytes < 256 * 1024)) { \
          KL(ngpus, cross_device_reduce_1stage);        \
        } else {                                        \
          KL(ngpus, cross_device_reduce_2stage);        \
        }                                               \
      }                                                 \
    }                                                   \
    break;                                              \
  }

    switch (world_size_) {
      REDUCE_CASE(2)
      REDUCE_CASE(4)
      REDUCE_CASE(6)
      REDUCE_CASE(8)
      default:
        throw std::runtime_error(
            "custom allreduce only supports num gpus in (2,4,6,8). Actual "
            "num "
            "gpus = " +
            std::to_string(world_size_));
    }
#undef REDUCE_CASE
#undef KL
  }

  void allgather(cudaStream_t stream, void* input, void* output, int size_bytes,
                 int threads = 512, int block_limit = defaultBlockLimit);
  template <typename T>
  void mnnvl_lamport_allgather(cudaStream_t stream, T* input, T* output,
                               void* local_buffer, void* multicast_buffer,
                               uint32_t* epochs, int size_bytes,
                               int stage_size_bytes);
  template <typename T>
  void reduce_scatter(cudaStream_t stream, T* input, T* output, int size,
                      int threads = 512, int block_limit = defaultBlockLimit);
  template <typename T>
  void mnnvl_lamport_reduce_scatter(cudaStream_t stream, T* input, T* output,
                                    void* local_buffer, uint32_t* epochs,
                                    int size, int stage_size_bytes);

  /* 析构时遍历关闭所有通过 cudaIpcOpenMemHandle 映射进本进程的对端显存段句柄。 */
  ~CustomAllreduce() {
    for (auto [_, ptr] : ipc_handles_) {
      CUDACHECK(cudaIpcCloseMemHandle(ptr));
    }
  }
};

}  // namespace vllm
