#pragma once

#include "custom_collective_common.cuh"

/*
 * 自定义低延迟 AllGather 与 ReduceScatter 设备核函数头文件（专供序列并行 Sequence Parallelism 直通调用）。
 * 包含两套核函数族：
 *   1. 单机 NVLink IPC 直读核函数（cross_device_all_gather / cross_device_reduce_scatter）：使用头尾跨卡 Signal 栅栏同步；
 *   2. 跨机/同机 Blackwell MNNVL Lamport 无栅栏核函数（mnnvl_lamport_all_gather / mnnvl_lamport_reduce_scatter_kernel）：
 *      利用 -0.0f (0x80000000U) 数据内联哨兵与 3-Stage 环形缓冲消除跨机前后同步栅栏，并通过 CUDA 12 PDL 与后续算子重叠。
 */
namespace vllm {

constexpr int kMnnvlLamportAgThreads = 128;
constexpr int kMnnvlLamportRsThreads = 256;
constexpr int kMnnvlLamportConcurrentPollMaxPacks = 8192;

using CopyPack = array_t<uint64_t, 2>;

/*
 * 单机 NVLink IPC 自定义 AllGather 核函数：
 * 入口栅栏确认全组所有卡均已将输入拷入各自的静态 IPC 缓冲 dp.ptrs[src_rank] 后，
 * 每张卡并行按 16B (CopyPack) 步长从所有卡的缓冲拉取数据拼入本地输出 result，最后经退出栅栏确保所有对端读完后再返回。
 */
template <int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_all_gather(RankData* _dp, RankSignals sg, Signal* self_sg,
                            CopyPack* __restrict__ result, int rank,
                            int size_per_rank) {
  auto dp = *_dp;
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  barrier_at_start<ngpus>(sg, self_sg, rank);
#pragma unroll
  for (int src_rank = 0; src_rank < ngpus; ++src_rank) {
    auto src = reinterpret_cast<const CopyPack*>(dp.ptrs[src_rank]);
    auto dst = result + src_rank * size_per_rank;
    for (int idx = tid; idx < size_per_rank; idx += stride) {
      dst[idx] = src[idx];
    }
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

/*
 * 单机 NVLink IPC 自定义 ReduceScatter 核函数：
 * 每张卡仅计算归属于本卡的第 rank 段分片（起始偏移 offset = rank * size_per_rank），
 * 跨卡从全部 ngpus 张卡对应偏移处拉取向量包在 FP32 寄存器中累加写入 result。
 */
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_scatter(RankData* _dp, RankSignals sg, Signal* self_sg,
                                T* __restrict__ result, int rank,
                                int size_per_rank) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto dp = *_dp;
  auto offset = rank * size_per_rank;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size_per_rank;
       idx += gridDim.x * blockDim.x) {
    reinterpret_cast<P*>(result)[idx] =
        packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], offset + idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

/* 将 16 字节向量包 P 与 4 个 32 位无符号整型字共享同一存储的联合体，用于按字检查和替换 0x80000000U 哨兵位模式。 */
template <typename P>
union LamportPack {
  P packed;
  uint32_t words[sizeof(P) / sizeof(uint32_t)];
};

/* 使用绕过 L1 Cache 的 128-bit volatile 向量指令原子加载一个 16B Lamport 数据包。 */
template <typename P>
DINLINE LamportPack<P> load_lamport_pack(const P* ptr) {
  static_assert(sizeof(P) == 16);
  LamportPack<P> value;
#if !defined(USE_ROCM)
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.words[0]), "=r"(value.words[1]),
                 "=r"(value.words[2]), "=r"(value.words[3])
               : "l"(ptr)
               : "memory");
#else
  const volatile uint32_t* src =
      reinterpret_cast<const volatile uint32_t*>(ptr);
  #pragma unroll
  for (int i = 0; i < sizeof(P) / sizeof(uint32_t); ++i) {
    value.words[i] = src[i];
  }
#endif
  return value;
}

/* 判断加载出的 16B 包中是否仍含有尚未被发送端覆盖的脏哨兵字（0x80000000U，即 FP32 -0.0f 或两个半精度 0.0/-0.0 组合）。 */
template <typename P>
DINLINE bool is_lamport_dirty(const LamportPack<P>& value) {
#pragma unroll
  for (int i = 0; i < sizeof(P) / sizeof(uint32_t); ++i) {
    if (value.words[i] == 0x80000000U) return true;
  }
  return false;
}

/* 生成全填满 0x80000000U 脏哨兵的 16B 包，用于擦除两轮前已消费完毕的环形槽位。 */
template <typename P>
DINLINE P lamport_sentinel() {
  LamportPack<P> value;
#pragma unroll
  for (int i = 0; i < sizeof(P) / sizeof(uint32_t); ++i) {
    value.words[i] = 0x80000000U;
  }
  return value.packed;
}

/*
 * 发送前净化真实载荷：若真实浮点数据中某个 32-bit 字恰好等于哨兵位模式 0x80000000U（对于 FP32 是 -0.0f；对于 FP16/BF16 是高半字 -0.0、低半字 +0.0），
 * 将其替换为数值完全等价的全零 +0.0（0x00000000U），确保任何合法发出的载荷绝不与未就绪哨兵冲突。
 */
template <typename P>
DINLINE P sanitize_lamport_payload(P packed) {
  LamportPack<P> value{.packed = packed};
#pragma unroll
  for (int i = 0; i < sizeof(P) / sizeof(uint32_t); ++i) {
    if (value.words[i] == 0x80000000U) value.words[i] = 0;
  }
  return value.packed;
}

/* 3-Stage 环形缓冲阶段计算：当前使用 current_stage 通信的同时，负责把两轮前（(current_stage + 2) % 3，即上一轮刚读完的阶段）重新刷回哨兵。 */
__host__ __device__ constexpr int mnnvl_lamport_dirty_stage(int current_stage) {
  return (current_stage + 2) % 3;
}

__host__ __device__ constexpr int mnnvl_lamport_next_stage(int current_stage) {
  return (current_stage + 1) % 3;
}

/*
 * 向 NVSwitch 绑定的多播虚拟地址 ptr 发射单条 128-bit 硬件多播写指令（multimem.st.relaxed.sys.global.v4.f32）：
 * 交换网硬件收到后自动将该 16B 数据包复制广播写入全组所有节点（最多 16 卡）各自对应的本地物理对称显存槽位。
 */
template <typename P>
DINLINE void store_multimem_lamport_payload(P* ptr, P packed) {
  static_assert(sizeof(P) == 16);
#if !defined(USE_ROCM) && CUDA_VERSION >= 12010 && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ >= 900)
  LamportPack<P> value{.packed = packed};
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(ptr), "r"(value.words[0]), "r"(value.words[1]),
                 "r"(value.words[2]), "r"(value.words[3])
               : "memory");
#elif defined(USE_ROCM)
  __builtin_trap();
#else
  asm volatile("trap;");
#endif
}

/* 自旋读取本地对称显存槽位直至 16B 包内不再包含任何 0x80000000U 哨兵字，返回已完整落盘的对端载荷。 */
template <typename P>
DINLINE P wait_lamport_payload(const P* ptr) {
  auto value = load_lamport_pack(ptr);
  while (is_lamport_dirty(value)) value = load_lamport_pack(ptr);
  return value.packed;
}

/* 针对小张量的非阻塞轮询收集：在循环内轮流探测所有尚未到达的远端卡槽位谁先到达就先收下，避免卡在某一张慢卡上串行死等。 */
template <typename P, int ngpus>
DINLINE void wait_lamport_payloads(const P* base, int rank, int rank_stride,
                                   P local_value, P (&values)[ngpus]) {
  bool ready[ngpus];
#pragma unroll
  for (int src_rank = 0; src_rank < ngpus; ++src_rank) {
    ready[src_rank] = src_rank == rank;
    if (src_rank == rank) values[src_rank] = local_value;
  }

  int remaining = ngpus - 1;
  while (remaining != 0) {
#pragma unroll
    for (int src_rank = 0; src_rank < ngpus; ++src_rank) {
      if (!ready[src_rank]) {
        auto value = load_lamport_pack(base + src_rank * rank_stride);
        if (!is_lamport_dirty(value)) {
          values[src_rank] = value.packed;
          ready[src_rank] = true;
          --remaining;
        }
      }
    }
  }
}

/* 按固定顺序 0 .. ngpus-1 等待并累加所有对端推入本地对称槽位的分片（本卡分片直接从输入 packed_input 读取，无需走共享缓冲）。 */
template <typename P, typename A, int ngpus>
DINLINE P reduce_lamport_payloads(const P* current_local, const P* packed_input,
                                  int rank, int size_per_rank, int idx) {
  P source_zero =
      rank == 0 ? packed_input[idx] : wait_lamport_payload(current_local + idx);
  A tmp = upcast(source_zero);
#pragma unroll
  for (int src_rank = 1; src_rank < ngpus; ++src_rank) {
    P value = src_rank == rank
                  ? packed_input[rank * size_per_rank + idx]
                  : wait_lamport_payload(current_local +
                                         src_rank * size_per_rank + idx);
    packed_assign_add(tmp, upcast(value));
  }
  return sanitize_lamport_payload(downcast<P>(tmp));
}

/* CTA 线程块级到达汇报：非首 Warp 发出非阻塞 arrive 即可继续向下干活，仅第 0 号 Warp 汇合后由线程 0 执行原子加 1 统计已完成发射的 CTA 数。 */
DINLINE void lamport_cta_arrive(uint32_t* counter) {
#if !defined(USE_ROCM)
  if (threadIdx.x < 32) {
    asm volatile("barrier.cta.sync 1, %0;" : : "r"(blockDim.x) : "memory");
    if (threadIdx.x == 0) {
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      asm volatile("red.async.release.global.gpu.add.u32 [%0], 1;"
                   :
                   : "l"(counter)
                   : "memory");
  #elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      asm volatile("red.release.global.gpu.add.u32 [%0], 1;"
                   :
                   : "l"(counter)
                   : "memory");
  #else
      atomicAdd(counter, 1);
  #endif
    }
  } else {
    asm volatile("barrier.cta.arrive 1, %0;" : : "r"(blockDim.x) : "memory");
  }
#else
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(counter, 1);
#endif
}

/*
 * MNNVL Lamport 无栅栏硬件多播 AllGather 核函数：
 *   1. 等待前序依赖算子写完 input（cudaGridDependencySynchronize），读取本地分片并通过 multimem.st 向全组多播写出；
 *   2. 发出多播后立即调用 cudaTriggerProgrammaticLaunchCompletion 允许下游算子预启动，并在等待跨机数据包飞行途中顺手把 dirty_stage 槽位刷回哨兵；
 *   3. 轮询本地对称缓冲 current_local 收齐全部对端多播包写入 result，最后由全局 0 号线程等所有 CTA 到达后推进 epochs[0] 至下一阶段。
 */
template <typename T, int ngpus>
__global__ void __launch_bounds__(kMnnvlLamportAgThreads, 1)
    mnnvl_lamport_all_gather(RankData* _dp, const T* __restrict__ input,
                             T* __restrict__ result,
                             T* __restrict__ multicast_buffer,
                             uint32_t* __restrict__ epochs, int rank,
                             int size_per_rank, int stage_size) {
  using P = typename packed_t<T>::P;
#if !defined(USE_ROCM) && CUDA_VERSION >= 12000 && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  auto dp = *_dp;
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  uint32_t epoch = epochs[0];
  int current_stage = epoch % 3;
  int dirty_stage = mnnvl_lamport_dirty_stage(current_stage);
  int dirty_size = epochs[2 + dirty_stage];
  auto local_buffer = reinterpret_cast<P*>(const_cast<void*>(dp.ptrs[rank]));
  auto current_local = local_buffer + current_stage * stage_size;
  auto dirty_local = local_buffer + dirty_stage * stage_size;
  auto current_multicast =
      reinterpret_cast<P*>(multicast_buffer) + current_stage * stage_size;
  auto packed_input = reinterpret_cast<const P*>(input);
  auto packed_result = reinterpret_cast<P*>(result);

  int total_size = size_per_rank * ngpus;
  P local_value;
  if (tid < size_per_rank) {
    local_value = packed_input[tid];
    store_multimem_lamport_payload(
        current_multicast + rank * size_per_rank + tid,
        sanitize_lamport_payload(local_value));
  }
#if !defined(USE_ROCM) && CUDA_VERSION >= 12000 && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  lamport_cta_arrive(&epochs[1]);

  for (int idx = tid; idx < dirty_size; idx += stride) {
    dirty_local[idx] = lamport_sentinel<P>();
  }

  if (tid < size_per_rank) {
#pragma unroll
    for (int src_rank = 0; src_rank < ngpus; ++src_rank) {
      int output_idx = src_rank * size_per_rank + tid;
      P value = src_rank == rank
                    ? local_value
                    : wait_lamport_payload(current_local + output_idx);
      packed_result[output_idx] = value;
    }
  }

  if (tid == 0) {
    while (*reinterpret_cast<volatile uint32_t*>(&epochs[1]) < gridDim.x);
    epochs[2 + current_stage] = total_size;
    epochs[0] = mnnvl_lamport_next_stage(current_stage);
    epochs[1] = 0;
  }
}

/*
 * MNNVL Lamport 无栅栏单播推入 + 本地归约 ReduceScatter 核函数：
 *   1. 将网格线程块按 dst_rank = blockIdx.x % ngpus 划分为 ngpus 组：非本卡组（dst_rank != rank）负责将本卡输入中属于 dst_rank 的分片
 *      净化哨兵后单播直接推入目标卡 dst_rank 的对称显存槽位；
 *   2. 趁跨机单播飞行窗口并行将两轮前的 dirty_local 擦回负零哨兵；
 *   3. 本卡组（dst_rank == rank）等待其余所有卡推入本地 current_local 的分片到齐后，升格为 FP32 求和写入输出 result，最后由 tid==0 推进阶段游标。
 */
template <typename T, int ngpus>
__global__ void __launch_bounds__(kMnnvlLamportRsThreads, 1)
    mnnvl_lamport_reduce_scatter_kernel(RankData* _dp,
                                        const T* __restrict__ input,
                                        T* __restrict__ result,
                                        uint32_t* __restrict__ epochs, int rank,
                                        int size_per_rank, int stage_size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
#if !defined(USE_ROCM) && CUDA_VERSION >= 12000 && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  auto dp = *_dp;
  int dst_rank = blockIdx.x % ngpus;
  int tile = blockIdx.x / ngpus;
  int idx = tile * blockDim.x + threadIdx.x;
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  uint32_t epoch = epochs[0];
  int current_stage = epoch % 3;
  int dirty_stage = mnnvl_lamport_dirty_stage(current_stage);
  int dirty_size = epochs[2 + dirty_stage];
  auto local_buffer = reinterpret_cast<P*>(const_cast<void*>(dp.ptrs[rank]));
  auto current_local = local_buffer + current_stage * stage_size;
  auto dirty_local = local_buffer + dirty_stage * stage_size;
  auto packed_input = reinterpret_cast<const P*>(input);

  if (idx < size_per_rank && dst_rank != rank) {
    auto dst = reinterpret_cast<P*>(const_cast<void*>(dp.ptrs[dst_rank])) +
               current_stage * stage_size + rank * size_per_rank;
    auto src = packed_input + dst_rank * size_per_rank;
    dst[idx] = sanitize_lamport_payload(src[idx]);
  }
#if !defined(USE_ROCM) && CUDA_VERSION >= 12000 && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  lamport_cta_arrive(&epochs[1]);

  for (int idx = tid; idx < dirty_size; idx += stride) {
    dirty_local[idx] = lamport_sentinel<P>();
  }

  if (idx < size_per_rank && dst_rank == rank) {
    if constexpr (ngpus == 4) {
      if (size_per_rank > kMnnvlLamportConcurrentPollMaxPacks) {
        reinterpret_cast<P*>(result)[idx] =
            reduce_lamport_payloads<P, A, ngpus>(current_local, packed_input,
                                                 rank, size_per_rank, idx);
      } else {
        P values[ngpus];
        wait_lamport_payloads<P, ngpus>(
            current_local + idx, rank, size_per_rank,
            packed_input[rank * size_per_rank + idx], values);
        A tmp = upcast(values[0]);
#pragma unroll
        for (int src_rank = 1; src_rank < ngpus; ++src_rank) {
          packed_assign_add(tmp, upcast(values[src_rank]));
        }
        reinterpret_cast<P*>(result)[idx] =
            sanitize_lamport_payload(downcast<P>(tmp));
      }
    } else {
      reinterpret_cast<P*>(result)[idx] = reduce_lamport_payloads<P, A, ngpus>(
          current_local, packed_input, rank, size_per_rank, idx);
    }
  }

  if (tid == 0) {
    while (*reinterpret_cast<volatile uint32_t*>(&epochs[1]) < gridDim.x);
    epochs[2 + current_stage] = size_per_rank * ngpus;
    epochs[0] = mnnvl_lamport_next_stage(current_stage);
    epochs[1] = 0;
  }
}

}  // namespace vllm
